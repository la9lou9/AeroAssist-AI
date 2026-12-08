"""End-to-end text evaluation of the complete AeroAssist-TN pipeline.

Chain under test::

    text_raw -> classical intent model -> CRF NER -> dialogue manager
             -> simulated SQLite flight lookup / RAG -> template response

Gold intents/entities are also evaluated as an upper bound so the propagation
of NLU errors into dialogue success is visible.

Usage::

    python -m src.v2.e2e --split test
    python -m src.v2.e2e --split test --limit 500
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pycrfsuite

from src.v2.data import MODELS_V2, PROCESSED_V2, RAW_V2, REPORTS_V2, read_jsonl, write_json
from src.v2.dialogue import API_ACTIONS, RuleDialogueManager
from src.v2.nlg import factual_metrics, template_response
from src.v2.preprocess import Preprocessor
from src.v2.text import normalize_for_model, tokenize_with_offsets
from src.v2.train_ner import word_features


def bio_to_entities(tokens: list[dict], tags: list[str]) -> list[dict]:
    entities: list[dict] = []
    current: dict | None = None
    for token, tag in zip(tokens, tags):
        if tag == "O":
            if current:
                entities.append(current)
                current = None
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "B" or current is None or current["label"] != label:
            if current:
                entities.append(current)
            current = {
                "text": str(token["text"]),
                "label": label,
                "start": int(token["start"]),
                "end": int(token["end"]),
            }
        else:
            current["text"] += " " + str(token["text"])
            current["end"] = int(token["end"])
    if current:
        entities.append(current)
    return entities


class Pipeline:
    def __init__(self, models: Path) -> None:
        intent_path = models / "classical" / "intent.joblib"
        if not intent_path.exists():
            raise FileNotFoundError(f"{intent_path} missing; run train_classical first")
        artifact = joblib.load(intent_path)
        self.intent_pipeline = artifact["pipeline"]
        self.preprocessor = Preprocessor(artifact.get("preprocessing", "norm"))

        crf_path = models / "ner" / "crf.crfsuite"
        self.tagger = None
        if crf_path.exists():
            self.tagger = pycrfsuite.Tagger()
            self.tagger.open(str(crf_path))

        from src.v2.api import get_flight, init_db

        init_db(force=False)
        self.get_flight = get_flight

        from src.v2.api import BM25

        self.knowledge = BM25

    def predict_intent(self, text: str) -> str:
        return str(self.intent_pipeline.predict([self.preprocessor(text)])[0])

    def predict_entities(self, text: str) -> list[dict]:
        if self.tagger is None:
            return []
        normalized = normalize_for_model(text)
        tokens = tokenize_with_offsets(normalized)
        if not tokens:
            return []
        words = [str(token["text"]) for token in tokens]
        tags = self.tagger.tag(
            [word_features(words, index) for index in range(len(words))]
        )
        # Offsets come from the normalized text; re-align on the raw text via a
        # simple substring search so downstream slot values stay correct.
        entities = bio_to_entities(tokens, tags)
        for entity in entities:
            raw_index = text.find(entity["text"].replace(" ", ""))
            if raw_index >= 0:
                entity["start"] = raw_index
                entity["end"] = raw_index + len(entity["text"].replace(" ", ""))
        return entities


def run(rows: list[dict], pipeline: Pipeline | None, use_gold: bool, limit: int | None) -> dict:
    if limit:
        rows = rows[:limit]
    by_dialogue: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_dialogue[row["dialogue_id"]].append(row)

    manager = RuleDialogueManager()
    intents_expected: list[str] = []
    intents_predicted: list[str] = []
    actions_expected: list[str] = []
    actions_predicted: list[str] = []
    grounded: list[bool] = []
    dialogue_success: list[bool] = []
    latencies: list[float] = []
    errors: list[dict] = []

    for dialogue in by_dialogue.values():
        dialogue.sort(key=lambda item: item["turn_id"])
        manager.reset()
        successes = []
        for row in dialogue:
            if len(actions_expected) % 500 == 0 and actions_expected:
                print(f"  {len(actions_expected)}/{len(rows)} tours", flush=True)
            started = time.perf_counter()
            if use_gold or pipeline is None:
                intent = row["gold_intent"]
                entities = row["entities"]
            else:
                intent = pipeline.predict_intent(row["text_raw"])
                entities = pipeline.predict_entities(row["text_raw"])

            plan = manager.handle(row["text_raw"], intent, entities)

            flight = manager.state.first("flight_number")
            api_result = pipeline.get_flight(flight) if (pipeline and flight) else None
            documents = []
            if pipeline and (plan.source in ("rag", "hybrid") or plan.action == "search_unknown"):
                documents = pipeline.knowledge.search(row["text_raw"], top_k=1)
            answer = template_response(
                action=plan.action,
                intent=intent,
                api_result=api_result,
                documents=documents,
                missing_slots=plan.missing_slots,
                include_simulation_notice=bool(api_result),
            )
            latencies.append((time.perf_counter() - started) * 1000)

            intents_expected.append(row["gold_intent"])
            intents_predicted.append(intent)
            actions_expected.append(row["expected_action"])
            actions_predicted.append(plan.action)
            grounded.append(
                factual_metrics(answer, {"api_result": api_result, "documents": documents})["grounded"]
            )
            successes.append(plan.action == row["expected_action"])

            if plan.action != row["expected_action"] and len(errors) < 40:
                errors.append(
                    {
                        "id": row["id"],
                        "text": row["text_raw"],
                        "intent_expected": row["gold_intent"],
                        "intent_predicted": intent,
                        "action_expected": row["expected_action"],
                        "action_predicted": plan.action,
                        "answer": answer,
                    }
                )
        dialogue_success.append(all(successes))

    accuracy = sum(
        expected == predicted
        for expected, predicted in zip(actions_expected, actions_predicted)
    ) / max(1, len(actions_expected))
    intent_accuracy = sum(
        expected == predicted for expected, predicted in zip(intents_expected, intents_predicted)
    ) / max(1, len(intents_expected))

    return {
        "turns": len(actions_expected),
        "dialogues": len(by_dialogue),
        "intent_accuracy": intent_accuracy,
        "action_accuracy": accuracy,
        "dialogue_success_rate": float(np.mean(dialogue_success)) if dialogue_success else 0.0,
        "grounded_rate": float(np.mean(grounded)) if grounded else 0.0,
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    args = parser.parse_args()

    rows = read_jsonl(args.processed / args.split / "dialogue.jsonl")
    pipeline = Pipeline(args.models)

    gold = run(rows, None, use_gold=True, limit=args.limit)
    predicted = run(rows, pipeline, use_gold=False, limit=args.limit)

    report = {
        "split": args.split,
        "gold_upper_bound": {key: value for key, value in gold.items() if key != "errors"},
        "end_to_end": {key: value for key, value in predicted.items() if key != "errors"},
        "errors": predicted["errors"],
        "note": (
            "End-to-end text pipeline with predicted intent and CRF entities. "
            "Responses are grounded in the simulated SQLite flight table and the "
            "synthetic knowledge base. No human test labels."
        ),
    }
    write_json(args.reports / f"e2e_{args.split}.json", report)

    lines = [
        "# Évaluation de bout en bout (texte)",
        "",
        f"Splits : {args.split} · {predicted['turns']} tours · {predicted['dialogues']} dialogues.",
        "",
        "| Condition | Intent acc. | Action acc. | Succès dialogue | Réponses ancrées | Latence moyenne |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Intentions gold (borne haute) | {gold['intent_accuracy']:.4f} | "
        f"{gold['action_accuracy']:.4f} | {gold['dialogue_success_rate']:.4f} | "
        f"{gold['grounded_rate']:.4f} | {gold['latency_ms_mean']:.1f} ms |",
        f"| Pipeline complet (intent + NER prédits) | {predicted['intent_accuracy']:.4f} | "
        f"{predicted['action_accuracy']:.4f} | {predicted['dialogue_success_rate']:.4f} | "
        f"{predicted['grounded_rate']:.4f} | {predicted['latency_ms_mean']:.1f} ms |",
        "",
        "Le taux ancré vérifie que chaque nombre de la réponse existe dans le contexte",
        "API/RAG. Les vols sont fictifs et le corpus est synthétique.",
        "",
    ]
    (args.reports / f"e2e_{args.split}.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in predicted.items() if k != "errors"}, indent=2))
    print(f"Saved: {args.reports / f'e2e_{args.split}.json'}")


if __name__ == "__main__":
    main()
