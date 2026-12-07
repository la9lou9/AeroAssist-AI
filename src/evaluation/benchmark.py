
"""Benchmark pretrained AeroAssist NLU classifiers."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from sklearn.preprocessing import MultiLabelBinarizer

from src.nlu.registry import build_registry
from src.nlu.engine import NLUEngine


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports" / "evaluation"


def load_dataset(task, limit, seed):

    path = DATA_DIR / f"{task}.jsonl"

    with path.open(encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not records:
        raise ValueError("Dataset is empty.")

    if limit > 0 and limit < len(records):

        records = random.Random(seed).sample(
            records,
            limit
        )

    return records, path


def get_labels(task):

    if task == "sentiment":

        return [
            "negative",
            "neutral",
            "positive"
        ]

    path = ROOT_DIR / "data" / "raw" / "emotions.txt"

    return [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def calculate_metrics(
    task,
    expected,
    predicted,
    labels
):

    allowed = set(labels)

    for values in expected + predicted:

        if not set(values).issubset(allowed):

            raise ValueError(
                f"Unexpected labels: {values}"
            )

    if task == "sentiment":

        if any(
            len(values) != 1
            for values in expected + predicted
        ):

            raise ValueError(
                "Sentiment requires exactly one label."
            )

        y_true = [values[0] for values in expected]

        y_pred = [values[0] for values in predicted]

        report_options = {
            "labels": labels
        }

    else:

        encoder = MultiLabelBinarizer(
            classes=labels
        )

        y_true = encoder.fit_transform(expected)

        y_pred = encoder.transform(predicted)

        report_options = {
            "target_names": labels
        }

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        )
    }

    for average in ["macro", "micro"]:

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average=average,
                zero_division=0,
                **(
                    {"labels": labels}
                    if task == "sentiment"
                    else {}
                )
            )
        )

        metrics[average] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }

    metrics["classification_report"] = (
        classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0,
            **report_options
        )
    )

    matrix = None

    if task == "sentiment":

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        )

    return metrics, matrix


def benchmark(task, limit, seed):

    records, dataset_path = load_dataset(
        task,
        limit,
        seed
    )

    labels = get_labels(task)

    registry = build_registry()

    engine = NLUEngine(registry)

    print(f"\nTask: {task}")
    print(f"Examples: {len(records)}")

    # Load and warm up the selected model.
    # Exclude this call from inference latency.

    print("\nWarming up model...")

    start = time.perf_counter()

    engine.analyze(
        "Hello, I need some assistance.",
        tasks=[task]
    )

    warmup_ms = (
        time.perf_counter() - start
    ) * 1000

    expected = []

    predicted = []

    latencies = []

    rows = []

    print("\nRunning evaluation...")

    for index, record in enumerate(records, 1):

        result = engine.analyze(
            record["text"],
            tasks=[task]
        )["tasks"][task]

        true_labels = record["labels"]

        predicted_labels = result["labels"]

        latency = result["latency_ms"]

        expected.append(true_labels)

        predicted.append(predicted_labels)

        latencies.append(latency)

        rows.append({
            "id": record["id"],
            "text": record["text"],
            "expected": json.dumps(true_labels),
            "predicted": json.dumps(predicted_labels),
            "correct": (
                set(true_labels)
                == set(predicted_labels)
            ),
            "scores": json.dumps(result["scores"]),
            "latency_ms": latency
        })

        if index % 25 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}",
                flush=True
            )

    metrics, matrix = calculate_metrics(
        task,
        expected,
        predicted,
        labels
    )

    metrics["task"] = task

    metrics["model"] = registry.get(task).model_id

    metrics["samples"] = len(records)

    metrics["seed"] = seed

    metrics["dataset_sha256"] = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    metrics["latency"] = {
        "warmup_ms": round(warmup_ms, 2),
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(
            np.percentile(latencies, 95)
        )
    }

    metrics["actual_label_support"] = {
        label: sum(
            label in values
            for values in expected
        )
        for label in labels
    }

    model = registry.get(task)

    if task == "emotion":

        metrics["threshold"] = getattr(
            model,
            "threshold",
            None
        )

    output_dir = (
        REPORT_DIR
        / task
        / f"seed_{seed}_n_{len(records)}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions_df = pd.DataFrame(rows)

    predictions_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    predictions_df[
        ~predictions_df["correct"]
    ].to_csv(
        output_dir / "errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with (output_dir / "metrics.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    if matrix is not None:

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        ).to_csv(
            output_dir / "confusion_matrix.csv"
        )

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)

    print(f"Model: {metrics['model']}")

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro']['f1']:.4f}"
    )

    print(
        f"Micro F1: "
        f"{metrics['micro']['f1']:.4f}"
    )

    print(
        f"Mean latency: "
        f"{metrics['latency']['mean_ms']:.2f} ms"
    )

    print(f"\nReports saved to: {output_dir}")


def main():

    parser = argparse.ArgumentParser(
        description="AeroAssist NLU Benchmark"
    )

    parser.add_argument(
        "--task",
        choices=["sentiment", "emotion"],
        required=True
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.limit < 0:

        parser.error("--limit must be >= 0")

    benchmark(
        args.task,
        args.limit,
        args.seed
    )


if __name__ == "__main__":
    main()
