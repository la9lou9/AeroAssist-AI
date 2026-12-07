
"""Public dataset benchmarks for Intent, Topic and GLiNER."""

import argparse
import hashlib
import json
import random

from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.nlu.registry import build_registry
from src.nlu.engine import NLUEngine


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"

REPORTS = (
    ROOT / "reports" / "evaluation" / "public_airport"
)

CONFIG = ROOT / "configs" / "models.json"

TASKS = ["intent", "topic", "slots"]


def save_json(path, content):

    path.write_text(
        json.dumps(
            content,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def load_jsonl(path):

    records = [

        json.loads(line)

        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    if not records:

        raise ValueError(
            f"Empty dataset: {path}"
        )

    return records


def balanced_sample(records, limit, seed):

    if limit == 0:
        return records

    groups = defaultdict(list)

    for record in records:

        groups[record["intent"]].append(record)

    labels = sorted(groups)

    base, remainder = divmod(
        limit,
        len(labels)
    )

    rng = random.Random(seed)

    selected = []

    for index, label in enumerate(labels):

        count = base + int(index < remainder)

        if len(groups[label]) < count:

            raise ValueError(
                f"Not enough examples for {label}. "
                f"Required: {count}, "
                f"available: {len(groups[label])}"
            )

        selected.extend(
            rng.sample(groups[label], count)
        )

    rng.shuffle(selected)

    return selected


def load_dataset(task, limit, seed):

    if task in {"intent", "topic"}:

        path = DATA / "bitext_airport.jsonl"

        records = load_jsonl(path)

        records = balanced_sample(
            records,
            limit,
            seed
        )

    else:

        path = DATA / "atis_slots.jsonl"

        records = load_jsonl(path)

        if limit > 0:

            if limit > len(records):

                raise ValueError(
                    "Not enough ATIS examples."
                )

            records = random.Random(seed).sample(
                records,
                limit
            )

    return records, path


def latency_metrics(values):

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(
            np.percentile(values, 95)
        )
    }


def entity_set(entities, allowed_labels):

    return {

        (
            int(entity["start"]),
            int(entity["end"]),
            entity["label"]
        )

        for entity in entities

        if entity["label"] in allowed_labels
    }


def entity_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def evaluate_classification(
    engine,
    task,
    records,
    config,
    output_dir
):

    expected = []
    predicted = []

    latencies = []

    rows = []

    top3_correct = 0

    configured_labels = config[task]["labels"]

    for index, record in enumerate(records, 1):

        result = engine.analyze(
            record["text"],
            tasks=[task]
        )["tasks"][task]

        y_true = record[task]

        y_pred = result["label"]

        if y_pred not in configured_labels:

            raise ValueError(
                f"Unexpected prediction: {y_pred}"
            )

        expected.append(y_true)

        predicted.append(y_pred)

        latencies.append(
            result["latency_ms"]
        )

        top3 = sorted(
            result["scores"],
            key=result["scores"].get,
            reverse=True
        )[:3]

        if y_true in top3:

            top3_correct += 1

        rows.append({
            "id": record["id"],
            "text": record["text"],
            "expected": y_true,
            "predicted": y_pred,
            "correct": y_true == y_pred,
            "top3": top3,
            "scores": result["scores"],
            "latency_ms": result["latency_ms"]
        })

        if index % 25 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}",
                flush=True
            )

    # Calculate Macro F1 only for classes
    # represented by the ground truth.
    #
    # The model still predicts from ALL
    # its configured candidate labels.

    supported_labels = sorted(
        set(expected)
    )

    metrics = {

        "accuracy": float(
            accuracy_score(expected, predicted)
        ),

        "macro_f1": float(
            f1_score(
                expected,
                predicted,
                labels=supported_labels,
                average="macro",
                zero_division=0
            )
        ),

        "micro_f1": float(
            f1_score(
                expected,
                predicted,
                labels=configured_labels,
                average="micro",
                zero_division=0
            )
        ),

        "top3_accuracy": (
            top3_correct / len(records)
        ),

        "evaluated_labels": supported_labels,

        "all_model_labels": configured_labels,

        "missing_ground_truth_labels": sorted(
            set(configured_labels)
            - set(supported_labels)
        ),

        "label_support": dict(
            Counter(expected)
        ),

        "classification_report": classification_report(
            expected,
            predicted,
            labels=configured_labels,
            output_dict=True,
            zero_division=0
        ),

        "latency": latency_metrics(latencies)
    }

    matrix = confusion_matrix(
        expected,
        predicted,
        labels=configured_labels
    )

    pd.DataFrame(
        matrix,
        index=configured_labels,
        columns=configured_labels
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    save_json(
        output_dir / "predictions.json",
        rows
    )

    save_json(
        output_dir / "errors.json",
        [
            row for row in rows
            if not row["correct"]
        ]
    )

    print(f"\nAccuracy: {metrics['accuracy']:.4f}")

    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print(f"Micro F1: {metrics['micro_f1']:.4f}")

    print(
        f"Top-3 Accuracy: "
        f"{metrics['top3_accuracy']:.4f}"
    )

    print(
        "Class coverage:",
        f"{len(supported_labels)}/"
        f"{len(configured_labels)}"
    )

    return metrics


def evaluate_slots(
    engine,
    records,
    config,
    output_dir
):

    metadata = json.loads(
        (DATA / "airport_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    allowed = set(
        metadata["supported_slot_labels"]
    )

    tp = 0
    fp = 0
    fn = 0

    exact_matches = 0

    ignored_predictions = 0

    latencies = []

    rows = []

    per_type = {

        label: {"tp": 0, "fp": 0, "fn": 0}

        for label in allowed
    }

    for index, record in enumerate(records, 1):

        result = engine.analyze(
            record["text"],
            tasks=["slots"]
        )["tasks"]["slots"]

        expected_entities = record["entities"]

        predicted_entities = result["entities"]

        y_true = entity_set(
            expected_entities,
            allowed
        )

        y_pred = entity_set(
            predicted_entities,
            allowed
        )

        ignored_predictions += sum(

            entity["label"] not in allowed

            for entity in predicted_entities
        )

        true_positives = y_true & y_pred

        false_positives = y_pred - y_true

        false_negatives = y_true - y_pred

        tp += len(true_positives)
        fp += len(false_positives)
        fn += len(false_negatives)

        for name, values in [

            ("tp", true_positives),
            ("fp", false_positives),
            ("fn", false_negatives)

        ]:

            for _, _, label in values:

                per_type[label][name] += 1

        correct = y_true == y_pred

        if correct:

            exact_matches += 1

        latencies.append(
            result["latency_ms"]
        )

        rows.append({

            "id": record["id"],

            "text": record["text"],

            "expected": expected_entities,

            "predicted": predicted_entities,

            "correct": correct,

            "true_positives": len(true_positives),

            "false_positives": len(false_positives),

            "false_negatives": len(false_negatives),

            "latency_ms": result["latency_ms"]
        })

        if index % 25 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}",
                flush=True
            )

    metrics = entity_metrics(tp, fp, fn)

    metrics["exact_match_accuracy"] = (
        exact_matches / len(records)
    )

    metrics["evaluated_entity_types"] = sorted(
        allowed
    )

    metrics["excluded_entity_types"] = sorted(
        set(config["slots"]["labels"]) - allowed
    )

    metrics["ignored_predictions"] = (
        ignored_predictions
    )

    metrics["entity_support"] = {

        label: sum(

            entity["label"] == label

            for record in records

            for entity in record["entities"]
        )

        for label in sorted(allowed)
    }

    metrics["per_entity_type"] = {

        label: entity_metrics(

            counts["tp"],
            counts["fp"],
            counts["fn"]
        )

        for label, counts in per_type.items()
    }

    metrics["latency"] = latency_metrics(
        latencies
    )

    save_json(
        output_dir / "predictions.json",
        rows
    )

    save_json(
        output_dir / "errors.json",
        [
            row for row in rows
            if not row["correct"]
        ]
    )

    print(f"\nPrecision: {metrics['precision']:.4f}")

    print(f"Recall: {metrics['recall']:.4f}")

    print(f"Entity F1: {metrics['f1']:.4f}")

    print(
        f"Exact Match Accuracy: "
        f"{metrics['exact_match_accuracy']:.4f}"
    )

    print(
        "Entity type coverage:",
        f"{len(allowed)}/"
        f"{len(config['slots']['labels'])}"
    )

    return metrics


def benchmark(task, limit, seed, run_dir):

    records, dataset_path = load_dataset(
        task,
        limit,
        seed
    )

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    registry = build_registry()

    engine = NLUEngine(registry)

    output_dir = run_dir / task

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)

    print(f"TASK: {task.upper()}")

    print(f"Model: {registry.get(task).model_id}")

    print(f"Examples: {len(records)}")

    print("=" * 60)

    print("\nWarming up model...")

    engine.analyze(
        "Is my flight TU720 delayed?",
        tasks=[task]
    )

    print("\nRunning evaluation...")

    if task == "slots":

        metrics = evaluate_slots(
            engine,
            records,
            config,
            output_dir
        )

    else:

        metrics = evaluate_classification(
            engine,
            task,
            records,
            config,
            output_dir
        )

    metrics["task"] = task

    metrics["model"] = registry.get(task).model_id

    metrics["samples"] = len(records)

    metrics["seed"] = seed

    metrics["dataset"] = dataset_path.name

    metrics["dataset_sha256"] = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    metrics["duplicate_texts"] = (

        len(records)
        - len({record["text"] for record in records})
    )

    save_json(
        output_dir / "metrics.json",
        metrics
    )

    save_json(
        output_dir / "config_snapshot.json",
        config
    )

    save_json(
        output_dir / "sample_ids.json",
        [record["id"] for record in records]
    )

    print(
        f"\nMean latency: "
        f"{metrics['latency']['mean_ms']:.2f} ms"
    )

    print(f"Reports saved to: {output_dir}")

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description="Public Airport NLU Benchmark"
    )

    parser.add_argument(
        "--task",
        choices=[*TASKS, "all"],
        default="all"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.limit < 0:

        parser.error(
            "--limit must be >= 0"
        )

    selected = (

        TASKS

        if args.task == "all"

        else [args.task]
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = REPORTS / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {}

    for task in selected:

        summary[task] = benchmark(
            task,
            args.limit,
            args.seed,
            run_dir
        )

    save_json(
        run_dir / "summary.json",
        summary
    )

    print("\n" + "=" * 60)

    print("ALL BENCHMARKS COMPLETED")

    print("=" * 60)

    print(f"Final reports: {run_dir}")


if __name__ == "__main__":

    main()
