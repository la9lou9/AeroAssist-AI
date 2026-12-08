"""Audit AeroAssist-TN V2 and build one sub-dataset per task.

Usage::

    python -m src.v2.prepare
    python -m src.v2.prepare --raw data/raw/v2 --out data/processed/v2

The source splits are never re-split: every output row keeps the original
``split`` value and dialogues stay in a single split.  ``text_raw`` is always
kept as the reference text so entity offsets remain valid.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
import unicodedata
from pathlib import Path

from src.v2.data import (
    PROCESSED_V2,
    RAW_V2,
    REPORTS_V2,
    SPLITS,
    TASKS,
    load_all,
    load_knowledge,
    load_ontology,
    load_provenance,
    subset_dir,
    write_json,
    write_jsonl,
)
from src.v2.text import bio_from_entities, delexicalize, normalize_for_model, tokenize_with_offsets

ACTION_SLOTS = {
    "get_gate": ("FLIGHT_NUMBER",),
    "get_terminal": ("FLIGHT_NUMBER",),
    "get_departure_time": ("FLIGHT_NUMBER",),
    "get_arrival_time": ("FLIGHT_NUMBER",),
    "get_boarding_time": ("FLIGHT_NUMBER",),
    "get_flight_status": ("FLIGHT_NUMBER",),
    "check_cancellation": ("FLIGHT_NUMBER",),
    "ask_flight_number": ("FLIGHT_NUMBER",),
}

SLOT_KEYS = {
    "FLIGHT_NUMBER": "flight_number",
    "AIRLINE": "airline",
    "AIRPORT": "airport",
    "DESTINATION": "destination",
    "DATE": "date",
    "TIME": "time",
    "GATE": "gate",
    "TERMINAL": "terminal",
    "BOOKING_REFERENCE": "booking_reference",
    "WEIGHT": "weight",
    "PRICE": "price",
    "QUANTITY": "quantity",
    "AGE": "age",
    "VOLUME": "volume",
    "BATTERY_CAPACITY": "battery_capacity",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slot_value(entity: dict) -> str:
    return str(entity["text"]).strip()


def merge_slots(rows: list[dict]) -> dict[str, list[str]]:
    slots: dict[str, list[str]] = collections.defaultdict(list)
    for row in rows:
        for entity in row["entities"]:
            key = SLOT_KEYS.get(str(entity["label"]).upper())
            if not key:
                continue
            value = slot_value(entity)
            if value not in slots[key]:
                slots[key].append(value)
    return dict(sorted(slots.items()))


def history_for(dialogue_rows: list[dict], index: int) -> list[dict]:
    history: list[dict] = []
    for previous in dialogue_rows[:index]:
        history.append(
            {
                "role": "user",
                "text": previous["text_raw"],
                "turn_id": previous["turn_id"],
            }
        )
        history.append(
            {
                "role": "assistant",
                "text": previous["reponse_reference"],
                "action": previous["dialogue_action"],
                "turn_id": previous["turn_id"],
            }
        )
    return history


def history_text(history: list[dict]) -> str:
    return "\n".join(f"{item['role']}: {item['text']}" for item in history)


def task_row(row: dict, task: str, provenance: dict[str, dict]) -> dict:
    metadata = provenance.get(row["id"], {})
    return {
        "id": row["id"],
        "dialogue_id": row["dialogue_id"],
        "turn_id": row["turn_id"],
        "split": row["split"],
        "text": row["text_raw"],
        "text_raw": row["text_raw"],
        "label": row[task],
        "source": metadata.get("source"),
        "script": metadata.get("script"),
        "noisy": bool(metadata.get("noise", False)),
    }


def ner_row(row: dict, provenance: dict[str, dict]) -> tuple[dict, int]:
    tokens, tags, aligned = bio_from_entities(row["text_raw"], row["entities"])
    expanded = sum(1 for entity in aligned if entity["expanded"])
    metadata = provenance.get(row["id"], {})
    payload = {
        "id": row["id"],
        "dialogue_id": row["dialogue_id"],
        "turn_id": row["turn_id"],
        "split": row["split"],
        "text_raw": row["text_raw"],
        "tokens": tokens,
        "tags": tags,
        "bio": " ".join(tags),
        "entities": aligned,
        "source": metadata.get("source"),
        "script": metadata.get("script"),
        "noisy": bool(metadata.get("noise", False)),
    }
    return payload, expanded


def context_for(row: dict, knowledge: dict[str, dict]) -> tuple[dict, str]:
    documents = [
        {
            "document_id": document_id,
            "title": knowledge[document_id]["title"],
            "text": knowledge[document_id]["text"],
        }
        for document_id in row["relevant_documents"]
        if document_id in knowledge
    ]
    api_result = row["api_result"]
    if api_result and documents:
        context_type = "hybrid"
    elif api_result:
        context_type = "api"
    elif documents:
        context_type = "rag"
    else:
        context_type = "none"

    context = {
        "type": context_type,
        "api_result": api_result,
        "documents": documents,
    }
    parts: list[str] = []
    if api_result:
        parts.append(
            "Données API simulées: "
            + json.dumps(api_result, ensure_ascii=False, sort_keys=True)
        )
    for document in documents:
        parts.append(f"[{document['document_id']}] {document['text']}")
    return context, "\n".join(parts)


def dialogue_rows(rows: list[dict], provenance: dict[str, dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        grouped[row["dialogue_id"]].append(row)
    for dialogue in grouped.values():
        dialogue.sort(key=lambda item: item["turn_id"])

    output: list[dict] = []
    for dialogue_id, dialogue in grouped.items():
        for index, row in enumerate(dialogue):
            history = history_for(dialogue, index)
            state_before = merge_slots(dialogue[:index])
            state_with_current = merge_slots(dialogue[: index + 1])
            required = ACTION_SLOTS.get(row["dialogue_action"], ())
            missing = [
                SLOT_KEYS[label]
                for label in required
                if SLOT_KEYS[label] not in state_with_current
            ]
            metadata = provenance.get(row["id"], {})
            output.append(
                {
                    "id": row["id"],
                    "dialogue_id": dialogue_id,
                    "turn_id": row["turn_id"],
                    "split": row["split"],
                    "text_raw": row["text_raw"],
                    "history": history,
                    "history_text": history_text(history),
                    "state_before": state_before,
                    "state_with_current": state_with_current,
                    "expected_action": row["dialogue_action"],
                    "missing_slots": missing,
                    "gold_intent": row["intent"],
                    "gold_topic": row["topic"],
                    "entities": row["entities"],
                    "api_result": row["api_result"],
                    "relevant_documents": row["relevant_documents"],
                    "source": metadata.get("source"),
                    "noisy": bool(metadata.get("noise", False)),
                }
            )
    return output


def audit(all_rows: dict[str, list[dict]], knowledge: dict[str, dict], provenance: dict[str, dict]) -> dict:
    checks: dict[str, object] = {}
    issues: collections.Counter[str] = collections.Counter()
    rows = [row for split in SPLITS for row in all_rows[split]]

    schema = {
        "id",
        "dialogue_id",
        "turn_id",
        "text_raw",
        "topic",
        "intent",
        "sentiment",
        "emotion",
        "entities",
        "dialogue_action",
        "api_result",
        "relevant_documents",
        "reponse_reference",
        "split",
    }
    checks["schema_exact"] = all(set(row) == schema for row in rows)
    checks["records"] = len(rows)
    checks["unique_ids"] = len({row["id"] for row in rows}) == len(rows)
    checks["split_sizes"] = {split: len(all_rows[split]) for split in SPLITS}
    checks["split_field_matches"] = all(
        row["split"] == split for split in SPLITS for row in all_rows[split]
    )

    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        grouped[row["dialogue_id"]].append(row)
    dialogue_ok = True
    for dialogue in grouped.values():
        dialogue.sort(key=lambda item: item["turn_id"])
        if len({row["split"] for row in dialogue}) != 1:
            dialogue_ok = False
            issues["dialogue_cross_split"] += 1
        if [row["turn_id"] for row in dialogue] != list(range(1, len(dialogue) + 1)):
            dialogue_ok = False
            issues["dialogue_turn_gap"] += 1
    checks["dialogue_integrity"] = dialogue_ok
    checks["dialogues"] = len(grouped)
    checks["multi_turn_dialogues"] = sum(1 for value in grouped.values() if len(value) > 1)

    offsets_ok = True
    sorted_ok = True
    empty_entities = 0
    for row in rows:
        if not row["entities"]:
            empty_entities += 1
        for entity in row["entities"]:
            if (
                entity["start"] < 0
                or entity["end"] > len(row["text_raw"])
                or entity["start"] >= entity["end"]
                or row["text_raw"][entity["start"] : entity["end"]] != entity["text"]
            ):
                offsets_ok = False
                issues["invalid_offset"] += 1
        if any(
            first["end"] > second["start"]
            for first, second in zip(row["entities"], row["entities"][1:])
        ):
            sorted_ok = False
            issues["overlapping_or_unsorted_entities"] += 1
    checks["valid_entity_offsets"] = offsets_ok
    checks["entities_sorted_non_overlapping"] = sorted_ok
    checks["rows_without_entities"] = empty_entities

    checks["knowledge_documents"] = len(knowledge)
    checks["missing_document_references"] = sum(
        1
        for row in rows
        for document_id in row["relevant_documents"]
        if document_id not in knowledge
    )
    checks["non_simulated_api_rows"] = sum(
        1
        for row in rows
        if row["api_result"] is not None and not row["api_result"].get("is_simulated")
    )
    checks["api_rows"] = sum(1 for row in rows if row["api_result"])
    checks["rag_rows"] = sum(1 for row in rows if row["relevant_documents"])
    checks["hybrid_rows"] = sum(
        1 for row in rows if row["api_result"] and row["relevant_documents"]
    )

    # Response/API consistency checks copied from the corpus audit contract.
    for dialogue in grouped.values():
        for index, row in enumerate(dialogue):
            if row["intent"] == "provide_flight_number" and (
                index == 0 or dialogue[index - 1]["dialogue_action"] != "ask_flight_number"
            ):
                issues["orphan_flight_number"] += 1
            api_result = row["api_result"]
            if not api_result:
                if row["dialogue_action"] == "ask_flight_number":
                    pass
                continue
            flight_entities = [
                entity["text"]
                for entity in row["entities"]
                if entity["label"] == "FLIGHT_NUMBER"
            ]
            if flight_entities and api_result["flight_number"] not in flight_entities:
                issues["flight_mismatch"] += 1
            if api_result["status"] == "delayed":
                hour, minute = map(int, api_result["scheduled_departure"].split(":"))
                total = (hour * 60 + minute + api_result["delay_minutes"]) % 1440
                expected = f"{total // 60:02}:{total % 60:02}"
                if api_result["estimated_departure"] != expected:
                    issues["time_mismatch"] += 1
            if api_result["status"] == "cancelled" and any(
                api_result[key] is not None
                for key in (
                    "estimated_departure",
                    "estimated_arrival",
                    "gate",
                    "boarding_time",
                )
            ):
                issues["cancelled_nonnull"] += 1
            field = {
                "get_gate": "gate",
                "get_terminal": "terminal",
                "get_departure_time": "estimated_departure",
                "get_arrival_time": "estimated_arrival",
                "get_boarding_time": "boarding_time",
            }.get(row["dialogue_action"])
            if field and api_result[field] and api_result[field] not in row["reponse_reference"]:
                issues["response_missing_value"] += 1
            if row["dialogue_action"] == "ask_flight_number":
                issues["clarification_with_api"] += 1

    exact = {split: {row["text_raw"] for row in all_rows[split]} for split in SPLITS}
    normalized = {
        split: {normalize_for_model(row["text_raw"]) for row in all_rows[split]}
        for split in SPLITS
    }
    masked = {
        split: {
            delexicalize(row["text_raw"], row["entities"])
            for row in all_rows[split]
        }
        for split in SPLITS
    }
    checks["exact_text_duplicates_within_split"] = {
        split: len(all_rows[split]) - len(exact[split]) for split in SPLITS
    }
    checks["normalized_text_duplicates_within_split"] = {
        split: len(all_rows[split]) - len(normalized[split]) for split in SPLITS
    }
    checks["cross_split_overlap"] = {
        f"{first}/{second}": {
            "exact": len(exact[first] & exact[second]),
            "normalized": len(normalized[first] & normalized[second]),
            "masked": len(masked[first] & masked[second]),
        }
        for first, second in itertools.combinations(SPLITS, 2)
    }

    responses = {split: {row["reponse_reference"] for row in all_rows[split]} for split in SPLITS}
    response_skeletons = {
        split: {delexicalize(row["reponse_reference"]) for row in all_rows[split]}
        for split in SPLITS
    }
    checks["response_leakage"] = {
        f"train/{split}": {
            "exact": len(responses["train"] & responses[split]),
            "skeleton": len(response_skeletons["train"] & response_skeletons[split]),
            "share_exact": round(
                len(responses["train"] & responses[split]) / max(1, len(responses[split])), 4
            ),
            "share_skeleton": round(
                len(response_skeletons["train"] & response_skeletons[split])
                / max(1, len(response_skeletons[split])),
                4,
            ),
        }
        for split in ("validation", "test")
    }

    checks["label_distributions"] = {
        task: {
            split: dict(
                collections.Counter(row[task] for row in all_rows[split]).most_common()
            )
            for split in SPLITS
        }
        for task in TASKS
    }
    checks["entity_counts"] = dict(
        collections.Counter(
            entity["label"] for row in rows for entity in row["entities"]
        ).most_common()
    )
    checks["entity_count_per_row"] = dict(
        collections.Counter(len(row["entities"]) for row in rows).most_common()
    )
    checks["scripts"] = dict(
        collections.Counter(provenance.get(row["id"], {}).get("script") for row in rows)
    )
    checks["noise_share"] = round(
        sum(1 for row in rows if provenance.get(row["id"], {}).get("noise")) / len(rows), 4
    )
    checks["source_counts"] = dict(
        collections.Counter(
            provenance.get(row["id"], {}).get("source") for row in rows
        ).most_common()
    )
    checks["issues"] = dict(issues)
    checks["human_independent_test"] = {
        "available": False,
        "annotated_rows": 0,
        "status": "pending",
        "note": (
            "The corpus contains no human-annotated test set. A stratified review "
            "sample and guidelines are generated under reports/v2/human_review/."
        ),
    }
    checks["scope"] = (
        "Synthetic corpus; no human labels, no audio and no official operational data. "
        "Scores on this test do not estimate generalisation to real passengers."
    )
    return checks


def build_human_review_sample(all_rows: dict[str, list[dict]], output: Path) -> None:
    """Create a stratified review sheet; labels must still be filled by humans."""

    test_rows = all_rows["test"]
    by_intent: dict[str, list[dict]] = collections.defaultdict(list)
    for row in test_rows:
        by_intent[row["intent"]].append(row)

    sample: list[dict] = []
    for intent in sorted(by_intent):
        for row in by_intent[intent][:3]:
            sample.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "text_raw": row["text_raw"],
                    "proposed_topic": row["topic"],
                    "proposed_intent": row["intent"],
                    "proposed_sentiment": row["sentiment"],
                    "proposed_emotion": row["emotion"],
                    "proposed_entities": row["entities"],
                    "proposed_response": row["reponse_reference"],
                    "review_status": "pending",
                    "reviewer_1": {
                        "topic": None,
                        "intent": None,
                        "sentiment": None,
                        "emotion": None,
                        "entities": None,
                        "response_ok": None,
                        "naturalness_1_5": None,
                    },
                    "reviewer_2": {
                        "topic": None,
                        "intent": None,
                        "sentiment": None,
                        "emotion": None,
                        "entities": None,
                        "response_ok": None,
                        "naturalness_1_5": None,
                    },
                    "adjudication": None,
                }
            )

    write_jsonl(output / "test_review_sample.jsonl", sample)
    guidelines = """# Revue humaine indépendante — AeroAssist-TN V2

## Objectif

Constituer un test humain **indépendant** du corpus synthétique. Les labels
proposés ne doivent pas être copiés : deux annotateurs doivent juger le texte
seul, puis comparer et arbitrer les désaccords.

## Procédure

1. Choisir 150 à 300 tours de test, stratifiés par intention (le fichier
   `test_review_sample.jsonl` en contient 123, 3 par intention).
2. Recruter deux locuteurs tunisiens indépendants, si possible un arabophone
   et un locuteur Arabizi.
3. Chaque annotateur remplit `reviewer_1` / `reviewer_2` sans voir l'autre.
4. Calculer l'accord (Cohen's kappa) par tâche.
5. Arbitrer les désaccords et remplir `adjudication`.
6. Geler ces exemples : ils ne doivent jamais servir à l'entraînement ni au
   réglage des hyperparamètres.

## Définitions

- **topic** : thème principal de la demande (10 classes).
- **intent** : action précise attendue (41 classes).
- **sentiment** : polarité ressentie (négatif / neutre / positif).
- **emotion** : émotion exprimée (8 classes).
- **entities** : spans sur `text_raw` avec offsets Python, début inclus, fin
  exclue. Ne pas corriger silencieusement un offset : noter le désaccord.
- **response_ok** : la réponse proposée est-elle factuellement correcte,
  complète et naturelle en darija tunisienne ?
- **naturalness_1_5** : 1 = très artificiel, 5 = naturel.

## Limites

Sans ces annotations, tous les scores du projet restent des scores sur corpus
synthétique. Ils ne mesurent pas la généralisation aux vrais voyageurs.
"""
    (output / "README.md").write_text(guidelines, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_V2)
    parser.add_argument("--out", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    args = parser.parse_args()

    all_rows = load_all(args.raw)
    knowledge = load_knowledge(args.raw)
    provenance = load_provenance(args.raw)
    ontology = load_ontology(args.raw)

    report = audit(all_rows, knowledge, provenance)
    write_json(args.reports / "dataset_audit.json", report)

    manifest: dict[str, object] = {"source": str(args.raw), "files": {}}
    total_expanded = 0

    for split in SPLITS:
        rows = all_rows[split]
        directory = subset_dir(split, args.out)
        records: dict[str, list[dict]] = {task: [] for task in TASKS}
        ners: list[dict] = []
        for row in rows:
            for task in TASKS:
                records[task].append(task_row(row, task, provenance))
            ner, expanded = ner_row(row, provenance)
            total_expanded += expanded
            ners.append(ner)

        counts = {}
        for task in TASKS:
            path = directory / f"{task}.jsonl"
            counts[path.name] = write_jsonl(path, records[task])
        counts["ner.jsonl"] = write_jsonl(directory / "ner.jsonl", ners)

        dialogues = dialogue_rows(rows, provenance)
        counts["dialogue.jsonl"] = write_jsonl(directory / "dialogue.jsonl", dialogues)

        nlg: list[dict] = []
        retrieval: list[dict] = []
        history_by_dialogue: dict[str, list[dict]] = collections.defaultdict(list)
        for row in sorted(rows, key=lambda item: (item["dialogue_id"], item["turn_id"])):
            history = history_by_dialogue[row["dialogue_id"]]
            context, context_text = context_for(row, knowledge)
            nlg.append(
                {
                    "id": row["id"],
                    "dialogue_id": row["dialogue_id"],
                    "turn_id": row["turn_id"],
                    "split": split,
                    "question": row["text_raw"],
                    "history": list(history),
                    "history_text": history_text(history),
                    "context": context,
                    "context_text": context_text,
                    "response": row["reponse_reference"],
                    "dialogue_action": row["dialogue_action"],
                    "gold_intent": row["intent"],
                    "gold_topic": row["topic"],
                    "entities": row["entities"],
                }
            )
            if row["relevant_documents"]:
                retrieval.append(
                    {
                        "id": row["id"],
                        "split": split,
                        "question": row["text_raw"],
                        "positive_ids": row["relevant_documents"],
                        "positive_documents": [
                            {
                                "document_id": document_id,
                                "title": knowledge[document_id]["title"],
                                "text": knowledge[document_id]["text"],
                            }
                            for document_id in row["relevant_documents"]
                            if document_id in knowledge
                        ],
                    }
                )
            history.append({"role": "user", "text": row["text_raw"]})
            history.append(
                {"role": "assistant", "text": row["reponse_reference"]}
            )

        counts["nlg.jsonl"] = write_jsonl(directory / "nlg.jsonl", nlg)
        counts["retrieval.jsonl"] = write_jsonl(directory / "retrieval.jsonl", retrieval)

        manifest["files"][split] = counts
        print(f"{split}: {counts}", flush=True)

    # The one entity that starts inside a token is expanded to token boundaries.
    manifest["ner_expanded_entities"] = total_expanded
    manifest["ontology"] = ontology
    manifest["raw_sha256"] = {
        name: sha256(args.raw / name)
        for name in (
            "train.jsonl",
            "validation.jsonl",
            "test.jsonl",
            "knowledge_base.jsonl",
            "provenance.jsonl",
            "ontology.json",
        )
    }
    write_json(args.out / "manifest.json", manifest)

    build_human_review_sample(all_rows, args.reports / "human_review")
    print(f"audit: {args.reports / 'dataset_audit.json'}")
    print(f"subsets: {args.out}")
    print(f"human review: {args.reports / 'human_review'}")


if __name__ == "__main__":
    main()
