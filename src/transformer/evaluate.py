
"""Evaluate AeroAssist Transformer on unseen examples."""

import argparse
import json
import math
import re
import time
import unicodedata

from collections import defaultdict
from statistics import mean

import torch

from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from sacrebleu.metrics import BLEU, CHRF

from src.transformer.model import AeroTransformer

from src.transformer.train import (
    OUTPUT_DIR,
    load_records,
    prepare_dataset,
    collate_batch,
    run_epoch,
    generate
)


def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    # Remove Arabic diacritics and elongation marks.

    text = re.sub(
        r"[\u064B-\u065F\u0670\u0640]",
        "",
        text
    )

    text = text.casefold()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    return " ".join(text.split())


def extract_fact_values(text):

    text = unicodedata.normalize("NFKC", text)

    # Normalize Arabic and Persian digits.

    text = "".join(
        str(unicodedata.decimal(char))
        if char.isdecimal()
        else char
        for char in text
    )

    # Detect flight numbers, gates, identifiers,
    # times, prices and numeric values.

    values = re.findall(
        r"[A-Za-z]+-?\d+|\d+(?::\d+|[.,]\d+)?",
        text
    )

    return {
        value.upper().replace(",", ".")
        for value in values
    }


def calculate_metrics(rows):

    if not rows:

        return {}

    predictions = [
        row["prediction"] for row in rows
    ]

    references = [
        row["expected_answer"] for row in rows
    ]

    bleu = BLEU()

    chrf = CHRF()

    fact_rows = [
        row for row in rows
        if row["expected_values"]
    ]

    return {
        "examples": len(rows),

        "exact_match_percent": round(
            100 * mean(
                row["exact_match"]
                for row in rows
            ), 2
        ),

        "bleu": round(
            bleu.corpus_score(
                predictions,
                [references]
            ).score, 4
        ),

        "chrf": round(
            chrf.corpus_score(
                predictions,
                [references]
            ).score, 4
        ),

        "fact_value_match_percent": (
            round(
                100 * mean(
                    row["fact_value_match"]
                    for row in fact_rows
                ), 2
            )
            if fact_rows else None
        ),

        "fact_value_examples": len(fact_rows),

        "extra_values_percent": round(
            100 * mean(
                bool(row["extra_values"])
                for row in rows
            ), 2
        ),

        "empty_response_percent": round(
            100 * mean(
                not row["prediction"]
                for row in rows
            ), 2
        ),

        "mean_latency_ms": round(
            mean(
                row["latency_ms"]
                for row in rows
            ), 2
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    args = parser.parse_args()

    if args.threads < 1:

        parser.error("Threads must be positive.")

    if args.limit is not None and args.limit < 1:

        parser.error("Limit must be positive.")

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        parser.error("CUDA is unavailable.")

    torch.set_num_threads(args.threads)

    device = torch.device(
        "cuda"
        if (
            args.device != "cpu"
            and torch.cuda.is_available()
        )
        else "cpu"
    )

    print("===== TRANSFORMER EVALUATION =====")

    print(f"Device: {device}")

    # Load the trained tokenizer.

    print("\nLoading tokenizer...")

    tokenizer = Tokenizer.from_file(
        str(OUTPUT_DIR / "tokenizer.json")
    )

    # Load the trained checkpoint.

    print("Loading trained model...")

    checkpoint = torch.load(
        OUTPUT_DIR / "model.pt",
        map_location=device,
        weights_only=True
    )

    model = AeroTransformer(
        **checkpoint["config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Parameters: {parameters:,}")

    # Load unseen test examples.

    records = load_records("test")

    full_test_size = len(records)

    if args.limit is not None:

        records = records[:args.limit]

    if not records:

        raise ValueError("Empty test dataset.")

    print(f"Test examples: {len(records)}")

    test_data = prepare_dataset(
        records,
        tokenizer
    )

    loader = DataLoader(
        test_data,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0
    )

    # Evaluate token prediction loss.

    print("\n===== TEST LOSS =====")

    test_loss = run_epoch(
        model,
        loader,
        device,
        optimizer=None
    )

    if not math.isfinite(test_loss):

        raise RuntimeError("Non-finite test loss.")

    perplexity = (
        math.exp(test_loss)
        if test_loss < 700
        else None
    )

    print(f"Test loss: {test_loss:.4f}")

    print(f"Perplexity: {perplexity}")

    # Generate answers without teacher forcing.

    print("\n===== GENERATION EVALUATION =====")

    results = []

    groups = defaultdict(list)

    chrf_metric = CHRF()

    total_start = time.perf_counter()

    for index, record in enumerate(
        records,
        start=1
    ):

        if device.type == "cuda":

            torch.cuda.synchronize()

        start = time.perf_counter()

        prediction = generate(
            model,
            tokenizer,
            record["question"],
            record["context"],
            device
        )

        if device.type == "cuda":

            torch.cuda.synchronize()

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        expected = record["answer"]

        expected_values = extract_fact_values(
            expected
        )

        predicted_values = extract_fact_values(
            prediction
        )

        exact_match = (
            normalize(prediction)
            == normalize(expected)
        )

        fact_match = (
            expected_values == predicted_values
        )

        sentence_chrf = chrf_metric.sentence_score(
            prediction,
            [expected]
        ).score

        result = {
            "id": record["id"],
            "scenario_id": record["scenario_id"],
            "category": record["category"],
            "question_style": record["question_style"],
            "context_language": record["context_language"],
            "answerable": record["answerable"],
            "question": record["question"],
            "context": record["context"],
            "expected_answer": expected,
            "prediction": prediction,
            "exact_match": exact_match,
            "chrf": round(sentence_chrf, 4),
            "expected_values": sorted(expected_values),
            "predicted_values": sorted(predicted_values),
            "fact_value_match": fact_match,
            "missing_values": sorted(
                expected_values - predicted_values
            ),
            "extra_values": sorted(
                predicted_values - expected_values
            ),
            "latency_ms": round(latency_ms, 2)
        }

        results.append(result)

        groups[
            "category:" + record["category"]
        ].append(result)

        groups[
            "style:" + record["question_style"]
        ].append(result)

        groups[
            "language:" + record["context_language"]
        ].append(result)

        group_name = (
            "answerable"
            if record["answerable"]
            else "unanswerable"
        )

        groups[group_name].append(result)

        print(
            f"[{index}/{len(records)}]"
            f" | chrF: {sentence_chrf:.2f}"
            f" | Values: {fact_match}"
            f" | Time: {latency_ms:.1f} ms",
            flush=True
        )

    total_time = (
        time.perf_counter() - total_start
    )

    metrics = calculate_metrics(results)

    metrics["test_loss"] = round(test_loss, 6)

    metrics["perplexity"] = (
        round(perplexity, 4)
        if perplexity is not None
        else None
    )

    metrics["parameters"] = parameters

    metrics["device"] = str(device)

    metrics["total_generation_seconds"] = round(
        total_time, 2
    )

    metrics["full_test_set"] = (
        len(records) == full_test_size
    )

    report = {
        "model": "AeroAssist-Transformer",
        "architecture": "Encoder-Decoder from scratch",
        "metrics": metrics,
        "by_group": {
            name: calculate_metrics(rows)
            for name, rows in sorted(groups.items())
        },
        "predictions": results
    }

    filename = (
        "evaluation_report.json"
        if metrics["full_test_set"]
        else "evaluation_preview.json"
    )

    report_path = OUTPUT_DIR / filename

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n===== FINAL METRICS =====")

    print(
        json.dumps(
            metrics,
            indent=4
        )
    )

    print("\n===== SAMPLE PREDICTIONS =====")

    for row in results[:5]:

        print("\nQuestion:", row["question"])

        print("Context:", row["context"])

        print("Expected:", row["expected_answer"])

        print("Generated:", row["prediction"])

    print("\n===== EVALUATION COMPLETED =====")

    print(f"Report: {report_path}")


if __name__ == "__main__":

    main()
