
"""Per-class threshold optimization for emotion detection."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

from sklearn.preprocessing import MultiLabelBinarizer

from src.nlu.registry import build_registry
from src.nlu.engine import NLUEngine


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "emotion_validation.jsonl"
)

LABELS_PATH = (
    ROOT
    / "data"
    / "raw"
    / "emotions.txt"
)

CONFIG_PATH = ROOT / "configs" / "models.json"

REPORT_DIR = (
    ROOT
    / "reports"
    / "evaluation"
    / "emotion_optimization"
)

CANDIDATE_THRESHOLDS = [
    i / 100
    for i in range(5, 100, 5)
]


def load_data(limit, seed):

    records = [
        json.loads(line)

        for line in DATA_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    if not records:
        raise ValueError("Validation dataset is empty.")

    if limit > 0 and limit < len(records):

        records = random.Random(seed).sample(
            records,
            limit
        )

    labels = [
        line.strip()

        for line in LABELS_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    return records, labels


def collect_scores(records, labels):

    registry = build_registry()

    engine = NLUEngine(registry)

    expected = []
    all_scores = []

    print("\nCollecting validation scores...")

    for index, record in enumerate(records, 1):

        result = engine.analyze(
            record["text"],
            tasks=["emotion"]
        )["tasks"]["emotion"]

        expected.append(record["labels"])

        all_scores.append([
            result["scores"][label]
            for label in labels
        ])

        if index % 100 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}",
                flush=True
            )

    encoder = MultiLabelBinarizer(
        classes=labels
    )

    y_true = encoder.fit_transform(expected)

    scores = np.array(
        all_scores,
        dtype=np.float64
    )

    return y_true, scores


def calculate_metrics(y_true, y_pred):

    return {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "micro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            )
        ),

        "micro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            )
        ),

        "micro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            )
        )
    }


def optimize_global_threshold(y_true, scores):

    best_threshold = 0.5

    best_f1 = -1.0

    for threshold in CANDIDATE_THRESHOLDS:

        y_pred = (
            scores >= threshold
        ).astype(int)

        macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        if macro_f1 > best_f1:

            best_f1 = macro_f1

            best_threshold = threshold

    return best_threshold


def optimize_per_class(
    y_true,
    scores,
    labels,
    global_threshold,
    min_support
):

    thresholds = {}

    class_reports = {}

    print("\nOptimizing individual thresholds...")

    print(
        f"{'Emotion':<18} "
        f"{'Support':>8} "
        f"{'Threshold':>10} "
        f"{'F1':>8}"
    )

    print("-" * 50)

    for index, label in enumerate(labels):

        true_column = y_true[:, index]

        score_column = scores[:, index]

        support = int(true_column.sum())

        # Use global threshold as fallback.
        best_threshold = global_threshold

        baseline_prediction = (
            score_column >= global_threshold
        ).astype(int)

        best_f1 = f1_score(
            true_column,
            baseline_prediction,
            zero_division=0
        )

        optimized = False

        if (
            support >= min_support
            and support < len(true_column)
        ):

            optimized = True

            for threshold in CANDIDATE_THRESHOLDS:

                predicted_column = (
                    score_column >= threshold
                ).astype(int)

                current_f1 = f1_score(
                    true_column,
                    predicted_column,
                    zero_division=0
                )

                if current_f1 > best_f1:

                    best_f1 = current_f1

                    best_threshold = threshold

        thresholds[label] = round(
            float(best_threshold),
            2
        )

        class_reports[label] = {

            "support": support,

            "threshold": thresholds[label],

            "validation_f1": float(best_f1),

            "optimized": optimized
        }

        print(
            f"{label:<18} "
            f"{support:>8} "
            f"{best_threshold:>10.2f} "
            f"{best_f1:>8.4f}"
        )

    return thresholds, class_reports


def evaluate_thresholds(
    y_true,
    scores,
    labels,
    thresholds
):

    threshold_vector = np.array([
        thresholds[label]
        for label in labels
    ])

    y_pred = (
        scores >= threshold_vector
    ).astype(int)

    return calculate_metrics(
        y_true,
        y_pred
    )


def print_metrics(title, metrics):

    print(f"\n{title}")
    print("-" * 40)

    for name, value in metrics.items():

        print(f"{name:<20}: {value:.4f}")


def update_config(global_threshold, thresholds):

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    config["emotion"]["threshold"] = global_threshold

    config["emotion"]["thresholds"] = thresholds

    temporary_path = CONFIG_PATH.with_suffix(
        ".json.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            config,
            indent=4,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    temporary_path.replace(CONFIG_PATH)

    print(
        f"\nConfiguration updated: {CONFIG_PATH}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Optimize emotion thresholds."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of validation examples; 0 means all."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--min-support",
        type=int,
        default=20,
        help="Minimum positive samples per class."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Automatically update models.json."
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be >= 0")

    if args.min_support < 1:
        parser.error("--min-support must be >= 1")

    records, labels = load_data(
        args.limit,
        args.seed
    )

    print("=" * 55)
    print("AEROASSIST AI - EMOTION OPTIMIZATION")
    print("=" * 55)

    print(f"Validation examples: {len(records)}")
    print(f"Emotion classes: {len(labels)}")

    y_true, scores = collect_scores(
        records,
        labels
    )

    # Baseline: threshold 0.50.
    baseline_prediction = (
        scores >= 0.5
    ).astype(int)

    baseline_metrics = calculate_metrics(
        y_true,
        baseline_prediction
    )

    # Find best global threshold.
    global_threshold = optimize_global_threshold(
        y_true,
        scores
    )

    global_prediction = (
        scores >= global_threshold
    ).astype(int)

    global_metrics = calculate_metrics(
        y_true,
        global_prediction
    )

    # Find best individual threshold per emotion.
    thresholds, class_reports = optimize_per_class(
        y_true=y_true,
        scores=scores,
        labels=labels,
        global_threshold=global_threshold,
        min_support=args.min_support
    )

    optimized_metrics = evaluate_thresholds(
        y_true,
        scores,
        labels,
        thresholds
    )

    print_metrics(
        "BASELINE - THRESHOLD 0.50",
        baseline_metrics
    )

    print_metrics(
        f"GLOBAL OPTIMIZATION - {global_threshold:.2f}",
        global_metrics
    )

    print_metrics(
        "PER-CLASS OPTIMIZATION",
        optimized_metrics
    )

    report = {

        "dataset": str(DATA_PATH),

        "validation_samples": len(records),

        "seed": args.seed,

        "min_support": args.min_support,

        "optimization_metric": "macro_f1",

        "global_threshold": global_threshold,

        "thresholds": thresholds,

        "per_class_report": class_reports,

        "baseline_metrics": baseline_metrics,

        "global_metrics": global_metrics,

        "optimized_metrics": optimized_metrics
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR
        / f"thresholds_seed_{args.seed}_n_{len(records)}.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {report_path}")

    print("\nOptimized thresholds:")

    print(
        json.dumps(
            thresholds,
            indent=4
        )
    )

    if args.apply:

        update_config(
            global_threshold,
            thresholds
        )

    else:

        print(
            "\nUse --apply to update models.json."
        )


if __name__ == "__main__":

    main()
