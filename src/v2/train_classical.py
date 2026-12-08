"""Train and compare classical NLU baselines on the V2 sub-datasets.

Stage 1 compares preprocessing modes with a fixed strong pipeline.
Stage 2 compares vectorisers and classifiers with the best preprocessing.
The best validation configuration is evaluated once on the held-out test split.

Usage::

    python -m src.v2.train_classical
    python -m src.v2.train_classical --tasks intent sentiment --quick
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, TASKS, read_jsonl, write_json
from src.v2.preprocess import Preprocessor

MODES = ("raw", "norm", "norm_stem", "norm_arabizi")


def load_task(task: str, split: str, processed_dir: Path) -> tuple[list[str], list[str]]:
    rows = read_jsonl(processed_dir / split / f"{task}.jsonl")
    return [row["text"] for row in rows], [row["label"] for row in rows]


def make_vectorizer(kind: str) -> FeatureUnion | TfidfVectorizer:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=150_000,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=250_000,
    )
    if kind == "word":
        return word
    if kind == "char":
        return char
    if kind == "union":
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(kind)


def make_classifier(name: str):
    if name == "linear_svc":
        return LinearSVC(C=1.0, max_iter=5000, random_state=42)
    if name == "logreg":
        return LogisticRegression(
            C=5.0,
            max_iter=1500,
            n_jobs=-1,
            random_state=42,
        )
    if name == "complement_nb":
        return ComplementNB(alpha=0.5)
    raise ValueError(name)


def scores(expected: list[str], predicted: list[str], labels: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, labels=labels, average="macro", zero_division=0
    )
    micro = precision_recall_fscore_support(
        expected, predicted, labels=labels, average="micro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "micro_precision": float(micro[0]),
        "micro_recall": float(micro[1]),
        "micro_f1": float(micro[2]),
        "weighted_f1": float(
            f1_score(expected, predicted, labels=labels, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            expected, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "labels": labels,
    }


def fit_and_score(
    task: str,
    mode: str,
    vectorizer_kind: str,
    model_name: str,
    processed_dir: Path,
) -> tuple[dict, Pipeline, list[str]]:
    train_text, train_labels = load_task(task, "train", processed_dir)
    validation_text, validation_labels = load_task(task, "validation", processed_dir)
    processor = Preprocessor(mode)
    train_text = [processor(text) for text in train_text]
    validation_text = [processor(text) for text in validation_text]

    pipeline = Pipeline(
        [
            ("features", make_vectorizer(vectorizer_kind)),
            ("model", make_classifier(model_name)),
        ]
    )
    started = time.perf_counter()
    pipeline.fit(train_text, train_labels)
    train_seconds = time.perf_counter() - started

    labels = sorted(set(train_labels) | set(validation_labels))
    started = time.perf_counter()
    predicted = pipeline.predict(validation_text).tolist()
    latency_ms = (time.perf_counter() - started) * 1000 / max(1, len(validation_text))
    result = scores(validation_labels, predicted, labels)
    result["train_seconds"] = train_seconds
    result["validation_latency_ms_per_sample"] = latency_ms
    result["config"] = {
        "task": task,
        "preprocessing": mode,
        "vectorizer": vectorizer_kind,
        "model": model_name,
    }
    return result, pipeline, labels


def best_configuration(results: dict[str, dict]) -> str:
    return max(results, key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Only run preprocessing comparison and one vectoriser/model pair.",
    )
    args = parser.parse_args()

    report: dict[str, object] = {
        "dataset": str(args.processed),
        "method": (
            "Model selection on validation macro-F1; final test evaluated once. "
            "Text is never re-split. Synthetic corpus."
        ),
        "tasks": {},
    }

    for task in args.tasks:
        print(f"\n=== {task} ===", flush=True)
        task_report: dict[str, object] = {}
        preprocessing_results: dict[str, dict] = {}

        for mode in MODES:
            print(f"  preprocessing: {mode}", flush=True)
            result, _, _ = fit_and_score(
                task, mode, "union", "linear_svc", args.processed
            )
            preprocessing_results[mode] = result
            print(
                f"    val macro-F1={result['macro_f1']:.4f} "
                f"acc={result['accuracy']:.4f} ({result['train_seconds']:.1f}s)",
                flush=True,
            )
        task_report["preprocessing_validation"] = preprocessing_results
        best_mode = max(
            preprocessing_results,
            key=lambda name: preprocessing_results[name]["macro_f1"],
        )
        print(f"  best preprocessing: {best_mode}", flush=True)

        model_results: dict[str, dict] = {}
        vectorizers = ("word", "char", "union") if not args.quick else ("union",)
        models = (
            ("linear_svc", "logreg", "complement_nb")
            if not args.quick
            else ("linear_svc",)
        )
        for vectorizer_kind in vectorizers:
            for model_name in models:
                key = f"{vectorizer_kind}/{model_name}"
                print(f"  model: {key}", flush=True)
                result, pipeline, labels = fit_and_score(
                    task,
                    best_mode,
                    vectorizer_kind,
                    model_name,
                    args.processed,
                )
                model_results[key] = result
                print(
                    f"    val macro-F1={result['macro_f1']:.4f} "
                    f"acc={result['accuracy']:.4f} ({result['train_seconds']:.1f}s)",
                    flush=True,
                )

        task_report["model_validation"] = model_results
        best_key = best_configuration(model_results)
        best = model_results[best_key]
        print(f"  best model: {best_key}", flush=True)

        # Evaluate the selected pipeline once on test.
        train_text, train_labels = load_task(task, "train", args.processed)
        test_text, test_labels = load_task(task, "test", args.processed)
        processor = Preprocessor(best_mode)
        train_text = [processor(text) for text in train_text]
        test_text = [processor(text) for text in test_text]
        pipeline = Pipeline(
            [
                ("features", make_vectorizer(best["config"]["vectorizer"])),
                ("model", make_classifier(best["config"]["model"])),
            ]
        )
        pipeline.fit(train_text, train_labels)
        labels = sorted(set(train_labels) | set(test_labels))
        started = time.perf_counter()
        predicted = pipeline.predict(test_text).tolist()
        latency_ms = (time.perf_counter() - started) * 1000 / max(1, len(test_text))
        test_scores = scores(test_labels, predicted, labels)
        test_scores["latency_ms_per_sample"] = latency_ms
        task_report["best"] = {
            "preprocessing": best_mode,
            "vectorizer": best["config"]["vectorizer"],
            "model": best["config"]["model"],
            "validation": best,
            "test": test_scores,
        }
        print(
            f"  TEST macro-F1={test_scores['macro_f1']:.4f} "
            f"acc={test_scores['accuracy']:.4f}",
            flush=True,
        )

        output = args.models / "classical" / f"{task}.joblib"
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": pipeline,
                "labels": labels,
                "preprocessing": best_mode,
                "task": task,
            },
            output,
        )
        task_report["model_path"] = str(output)
        report["tasks"][task] = task_report
        # Write after every task so an interrupted run keeps finished tasks.
        write_json(args.reports / "nlu_classical.json", report)

    lines = [
        "# NLU classique — comparaison V2",
        "",
        "Sélection sur validation (macro-F1), test évalué une seule fois.",
        "Corpus synthétique : les scores ne mesurent pas la généralisation réelle.",
        "",
        "| Tâche | Prétraitement | Vectorisation | Modèle | Val macro-F1 | Test macro-F1 | Test accuracy |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for task, payload in report["tasks"].items():
        best = payload["best"]
        lines.append(
            f"| {task} | {best['preprocessing']} | {best['vectorizer']} | "
            f"{best['model']} | {best['validation']['macro_f1']:.4f} | "
            f"{best['test']['macro_f1']:.4f} | {best['test']['accuracy']:.4f} |"
        )
    lines += [
        "",
        "## Comparaison des prétraitements (union + LinearSVC)",
        "",
        "| Tâche | Mode | Val macro-F1 | Val accuracy |",
        "| --- | --- | ---: | ---: |",
    ]
    for task, payload in report["tasks"].items():
        for mode, result in payload["preprocessing_validation"].items():
            lines.append(
                f"| {task} | {mode} | {result['macro_f1']:.4f} | {result['accuracy']:.4f} |"
            )
    (args.reports / "nlu_classical.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {args.reports / 'nlu_classical.json'}")
    print(f"Saved: {args.reports / 'nlu_classical.md'}")


if __name__ == "__main__":
    main()
