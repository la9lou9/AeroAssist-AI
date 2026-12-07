
"""Evaluate airport intent, topic and slot filling models."""

import json
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.nlu.registry import build_registry
from src.nlu.engine import NLUEngine


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed" / "airport.jsonl"
)

CONFIG_PATH = ROOT / "configs" / "models.json"

REPORT_DIR = ROOT / "reports" / "evaluation" / "airport"

TASKS = ["intent", "topic", "slots"]


def load_dataset():

    records = [
        json.loads(line)
        for line in DATA_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not records:
        raise ValueError("Airport dataset is empty.")

    return records


def entity_set(entities):

    return {
        (
            entity["start"],
            entity["end"],
            entity["label"]
        )
        for entity in entities
    }


def entity_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def latency_metrics(latencies):

    return {
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(
            np.percentile(latencies, 95)
        )
    }


def classification_metrics(
    expected,
    predicted,
    top3,
    labels
):

    return {
        "accuracy": float(
            accuracy_score(expected, predicted)
        ),
        "macro_f1": float(
            f1_score(
                expected,
                predicted,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "micro_f1": float(
            f1_score(
                expected,
                predicted,
                labels=labels,
                average="micro",
                zero_division=0
            )
        ),
        "top3_accuracy": sum(
            true_label in candidates
            for true_label, candidates
            in zip(expected, top3)
        ) / len(expected),
        "classification_report": classification_report(
            expected,
            predicted,
            labels=labels,
            output_dict=True,
            zero_division=0
        )
    }


def save_json(path, content):

    path.write_text(
        json.dumps(
            content,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def main():

    records = load_dataset()

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    registry = build_registry()

    engine = NLUEngine(registry)

    print("=" * 60)
    print("AEROASSIST AIRPORT BENCHMARK")
    print("=" * 60)

    print(f"Examples: {len(records)}")
    print(f"Tasks: {', '.join(TASKS)}")

    # Warm-up: load all selected models.
    print("\nWarming up models...")

    engine.analyze(
        "Is flight TU720 delayed?",
        tasks=TASKS
    )

    expected = {
        "intent": [],
        "topic": []
    }

    predicted = {
        "intent": [],
        "topic": []
    }

    top3 = {
        "intent": [],
        "topic": []
    }

    latencies = {
        task: []
        for task in TASKS
    }

    total_latencies = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    exact_entity_matches = 0

    entity_counts = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in config["slots"]["labels"]
    }

    predictions = []
    errors = []

    print("\nRunning evaluation...\n")

    for index, record in enumerate(records, 1):

        text = record["text"]

        # Execute all three models using our NLU engine.

        result = engine.analyze(
            text,
            tasks=TASKS
        )

        task_results = result["tasks"]

        total_latencies.append(
            result["total_latency_ms"]
        )

        row = {
            "id": record["id"],
            "text": text
        }

        # Evaluate Intent and Topic classification.

        for task in ["intent", "topic"]:

            prediction = task_results[task]

            true_label = record[task]

            predicted_label = prediction["label"]

            expected[task].append(true_label)

            predicted[task].append(predicted_label)

            ranked_labels = sorted(
                prediction["scores"],
                key=prediction["scores"].get,
                reverse=True
            )

            top3[task].append(
                ranked_labels[:3]
            )

            latencies[task].append(
                prediction["latency_ms"]
            )

            correct = (
                true_label == predicted_label
            )

            row[task] = {
                "expected": true_label,
                "predicted": predicted_label,
                "scores": prediction["scores"],
                "correct": correct
            }

            if not correct:

                errors.append({
                    "id": record["id"],
                    "text": text,
                    "task": task,
                    "expected": true_label,
                    "predicted": predicted_label,
                    "scores": prediction["scores"]
                })

        # Evaluate GLiNER entity extraction.

        true_entities = entity_set(
            record["entities"]
        )

        detected_entities = entity_set(
            task_results["slots"]["entities"]
        )

        tp = true_entities & detected_entities

        fp = detected_entities - true_entities

        fn = true_entities - detected_entities

        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        for category, values in [
            ("tp", tp),
            ("fp", fp),
            ("fn", fn)
        ]:

            for start, end, label in values:

                entity_counts.setdefault(
                    label,
                    {"tp": 0, "fp": 0, "fn": 0}
                )

                entity_counts[label][category] += 1

        exact_match = (
            true_entities == detected_entities
        )

        if exact_match:
            exact_entity_matches += 1

        latencies["slots"].append(
            task_results["slots"]["latency_ms"]
        )

        row["slots"] = {
            "expected": record["entities"],
            "predicted": task_results["slots"]["entities"],
            "correct": exact_match,
            "true_positives": len(tp),
            "false_positives": len(fp),
            "false_negatives": len(fn)
        }

        if not exact_match:

            errors.append({
                "id": record["id"],
                "text": text,
                "task": "slots",
                "expected": record["entities"],
                "predicted": task_results["slots"]["entities"]
            })

        predictions.append(row)

        print(
            f"Processed {index}/{len(records)}",
            flush=True
        )

    # Create experiment directory.

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = REPORT_DIR / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Calculate final metrics.

    metrics = {
        "samples": len(records),
        "dataset_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest()
    }

    for task in ["intent", "topic"]:

        labels = config[task]["labels"]

        metrics[task] = classification_metrics(
            expected[task],
            predicted[task],
            top3[task],
            labels
        )

        metrics[task]["model"] = (
            registry.get(task).model_id
        )

        metrics[task]["latency"] = (
            latency_metrics(latencies[task])
        )

        matrix = confusion_matrix(
            expected[task],
            predicted[task],
            labels=labels
        )

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        ).to_csv(
            output_dir
            / f"{task}_confusion_matrix.csv"
        )

    metrics["slots"] = entity_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    metrics["slots"]["model"] = (
        registry.get("slots").model_id
    )

    metrics["slots"]["exact_match_accuracy"] = (
        exact_entity_matches / len(records)
    )

    metrics["slots"]["latency"] = (
        latency_metrics(latencies["slots"])
    )

    metrics["slots"]["per_entity_type"] = {
        label: entity_metrics(
            counts["tp"],
            counts["fp"],
            counts["fn"]
        )
        for label, counts in entity_counts.items()
    }

    metrics["total_nlu_latency"] = latency_metrics(
        total_latencies
    )

    # Save experiment artifacts.

    save_json(
        output_dir / "metrics.json",
        metrics
    )

    save_json(
        output_dir / "predictions.json",
        predictions
    )

    save_json(
        output_dir / "errors.json",
        errors
    )

    save_json(
        output_dir / "config_snapshot.json",
        config
    )

    # Display summary.

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for task in ["intent", "topic"]:

        result = metrics[task]

        print(f"\n{task.upper()}")

        print(f"Model: {result['model']}")

        print(
            f"Accuracy: {result['accuracy']:.4f}"
        )

        print(
            f"Macro F1: {result['macro_f1']:.4f}"
        )

        print(
            f"Micro F1: {result['micro_f1']:.4f}"
        )

        print(
            f"Top-3 Accuracy: "
            f"{result['top3_accuracy']:.4f}"
        )

        print(
            f"Mean latency: "
            f"{result['latency']['mean_ms']:.2f} ms"
        )

    slots = metrics["slots"]

    print("\nSLOT FILLING")

    print(f"Model: {slots['model']}")

    print(
        f"Precision: {slots['precision']:.4f}"
    )

    print(
        f"Recall: {slots['recall']:.4f}"
    )

    print(
        f"Entity F1: {slots['f1']:.4f}"
    )

    print(
        f"Exact Match Accuracy: "
        f"{slots['exact_match_accuracy']:.4f}"
    )

    print(
        f"Mean latency: "
        f"{slots['latency']['mean_ms']:.2f} ms"
    )

    print("\nTOTAL INFERENCE LATENCY")

    print(
        f"Mean: "
        f"{metrics['total_nlu_latency']['mean_ms']:.2f} ms"
    )

    print(f"\nReports saved to: {output_dir}")


if __name__ == "__main__":
    main()
