"""Slice-based robustness analysis on the synthetic test split.

Reports macro-F1 by script (Arabic/Arabizi), noise flag, intent and entity
count.  This is not a substitute for a human test but exposes shortcut-heavy
behaviour and Arabizi degradation.

Usage::

    python -m src.v2.robustness
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, TASKS, read_jsonl, write_json
from src.v2.preprocess import Preprocessor


def slice_metrics(labels: list[str], predictions: list[str]) -> dict:
    return {
        "rows": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    args = parser.parse_args()

    report: dict[str, object] = {"split": args.split, "tasks": {}}
    for task in TASKS:
        path = args.models / "classical" / f"{task}.joblib"
        if not path.exists():
            print(f"skip {task}: {path} missing")
            continue
        artifact = joblib.load(path)
        pipeline = artifact["pipeline"]
        processor = Preprocessor(artifact.get("preprocessing", "norm"))
        rows = read_jsonl(args.processed / args.split / f"{task}.jsonl")
        texts = [processor(row["text_raw"] if "text_raw" in row else row["text"]) for row in rows]
        labels = [row["label"] for row in rows]
        predictions = pipeline.predict(texts).tolist()

        slices: dict[str, dict] = {}
        for field in ("script", "noisy"):
            grouped: dict[str, list[int]] = defaultdict(list)
            for index, row in enumerate(rows):
                grouped[str(row.get(field))].append(index)
            slices[field] = {
                value: slice_metrics(
                    [labels[index] for index in indices],
                    [predictions[index] for index in indices],
                )
                for value, indices in grouped.items()
            }

        # Entity-count slices only exist because task rows carry no entities;
        # join on id with ner.jsonl.
        ner = {row["id"]: len(row["entities"]) for row in read_jsonl(args.processed / args.split / "ner.jsonl")}
        grouped_counts: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            count = ner.get(row["id"], 0)
            bucket = "0" if count == 0 else ("1" if count == 1 else "2+")
            grouped_counts[bucket].append(index)
        slices["entity_count"] = {
            value: slice_metrics(
                [labels[index] for index in indices],
                [predictions[index] for index in indices],
            )
            for value, indices in grouped_counts.items()
        }

        per_intent: dict[str, dict] = {}
        grouped_intents: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            grouped_intents[row["label"]].append(index)
        for label, indices in grouped_intents.items():
            per_intent[label] = slice_metrics(
                [labels[index] for index in indices],
                [predictions[index] for index in indices],
            )

        report["tasks"][task] = {
            "overall": slice_metrics(labels, predictions),
            "slices": slices,
            "per_label": per_intent,
            "preprocessing": artifact.get("preprocessing"),
        }
        print(f"{task}: overall macro-F1={report['tasks'][task]['overall']['macro_f1']:.4f}")
        for field, values in slices.items():
            print(f"  {field}: " + ", ".join(f"{key}={value['macro_f1']:.3f}" for key, value in values.items()))

    write_json(args.reports / "robustness.json", report)
    print(f"Saved: {args.reports / 'robustness.json'}")


if __name__ == "__main__":
    main()
