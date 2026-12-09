"""Fine-tune mT5-small on contextualised question -> response pairs.

The model receives the passenger question, the dialogue history and the
API/RAG context.  This is essential: schedules and gates must be read from the
context, never memorised as permanent facts.

Usage::

    python -m src.v2.train_nlg --epochs 1 --limit-train 8000
    python -m src.v2.train_nlg --smoke
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, read_jsonl, write_json
from src.v2.nlg import factual_metrics, normalize_answer

MAX_SOURCE = 256
MAX_TARGET = 96


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_input(row: dict) -> str:
    parts = [f"سؤال: {row['question']}"]
    if row.get("history_text"):
        parts.append(f"الحوار: {row['history_text']}")
    if row.get("context_text"):
        parts.append(f"المعلومات: {row['context_text']}")
    return "\n".join(parts)


class NLGDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_source: int = MAX_SOURCE, max_target: int = MAX_TARGET):
        self.rows = rows
        self.encodings = tokenizer(
            [make_input(row) for row in rows],
            truncation=True,
            max_length=max_source,
            padding=False,
        )
        self.targets = tokenizer(
            [row["response"] for row in rows],
            truncation=True,
            max_length=max_target,
            padding=False,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.targets["input_ids"][index],
            "id": self.rows[index]["id"],
        }


def collate(batch, pad_token_id: int):
    max_input = max(len(item["input_ids"]) for item in batch)
    max_target = max(len(item["labels"]) for item in batch)
    input_ids = torch.full((len(batch), max_input), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_input), dtype=torch.long)
    labels = torch.full((len(batch), max_target), -100, dtype=torch.long)
    for index, item in enumerate(batch):
        input_length = len(item["input_ids"])
        target_length = len(item["labels"])
        input_ids[index, :input_length] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[index, :input_length] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[index, :target_length] = torch.tensor(item["labels"], dtype=torch.long)
    return input_ids, attention_mask, labels, [item["id"] for item in batch]


@torch.no_grad()
def generate_predictions(model, tokenizer, rows: list[dict], device, batch_size: int, max_new_tokens: int = 64):
    model.eval()
    predictions = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        tokens = tokenizer(
            [make_input(row) for row in batch],
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE,
            return_tensors="pt",
        ).to(device)
        output = model.generate(
            **tokens,
            max_new_tokens=max_new_tokens,
            num_beams=2,
            do_sample=False,
        )
        decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
        predictions.extend(answer.strip() for answer in decoded)
    return predictions


def metrics(rows: list[dict], predictions: list[str]) -> dict:
    from rouge_score import rouge_scorer
    from sacrebleu.metrics import BLEU, CHRF

    bleu = BLEU()
    chrf = CHRF()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    references = [[row["response"] for row in rows]]
    corpus_bleu = bleu.corpus_score(predictions, references).score
    corpus_chrf = chrf.corpus_score(predictions, references).score
    rouge_l = [
        scorer.score(row["response"], prediction)["rougeL"].fmeasure
        for row, prediction in zip(rows, predictions)
    ]
    exact = sum(
        normalize_answer(prediction) == normalize_answer(row["response"])
        for row, prediction in zip(rows, predictions)
    ) / max(1, len(rows))
    factual = [factual_metrics(prediction, row["context"]) for row, prediction in zip(rows, predictions)]
    return {
        "rows": len(rows),
        "bleu": corpus_bleu,
        "chrf": corpus_chrf,
        "rouge_l_mean": float(np.mean(rouge_l)),
        "exact_match_normalized": exact,
        "grounded_rate": float(np.mean([item["grounded"] for item in factual])),
        "unsupported_number_rate": float(np.mean([item["unsupported_number_count"] > 0 for item in factual])),
        "examples": [
            {
                "id": row["id"],
                "question": row["question"],
                "reference": row["response"],
                "prediction": prediction,
                **factual[index],
            }
            for index, (row, prediction) in enumerate(zip(rows, predictions))
        ][:40],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/mt5-small")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-eval", type=int, default=300)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; model: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    train_rows = read_jsonl(args.processed / "train" / "nlg.jsonl")
    validation_rows = read_jsonl(args.processed / "validation" / "nlg.jsonl")
    test_rows = read_jsonl(args.processed / "test" / "nlg.jsonl")
    if args.smoke:
        args.limit_train = args.limit_train or 500
        args.limit_eval = 30
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]

    train_loader = DataLoader(
        NLGDataset(train_rows, tokenizer),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    from transformers import get_linear_schedule_with_warmup

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.05)),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, (input_ids, attention_mask, labels, _) in enumerate(train_loader, 1):
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    labels=labels.to(device),
                )
                loss = outputs.loss / args.gradient_accumulation
            scaler.scale(loss).backward()
            if step % args.gradient_accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item()) * args.gradient_accumulation
            if step % 100 == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss={total_loss / step:.4f}",
                    flush=True,
                )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, len(train_loader)),
                "seconds": time.perf_counter() - started,
            }
        )
        print(f"  epoch {epoch}: loss={history[-1]['train_loss']:.4f}", flush=True)

    validation_rows = validation_rows[: args.limit_eval]
    predictions = generate_predictions(model, tokenizer, validation_rows, device, args.batch_size * 2)
    validation_metrics = metrics(validation_rows, predictions)
    print(
        f"VALIDATION BLEU={validation_metrics['bleu']:.2f} "
        f"ROUGE-L={validation_metrics['rouge_l_mean']:.4f} "
        f"grounded={validation_metrics['grounded_rate']:.4f}",
        flush=True,
    )

    test_rows = test_rows[: args.limit_eval]
    test_predictions = generate_predictions(model, tokenizer, test_rows, device, args.batch_size * 2)
    test_metrics = metrics(test_rows, test_predictions)

    output = args.models / "nlg" / "mt5-small"
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)

    report = {
        "model": args.model,
        "epochs": args.epochs,
        "train_rows": len(train_rows),
        "history": history,
        "validation": validation_metrics,
        "test": test_metrics,
        "model_path": str(output),
        "note": (
            "The reference responses are synthetic templates and overlap with train "
            "(~22% exact / ~36% skeleton). BLEU/ROUGE are therefore optimistic. "
            "Factual grounding is measured against the provided context."
        ),
    }
    write_json(args.reports / "nlg_mt5.json", report)
    print(f"TEST BLEU={test_metrics['bleu']:.2f} ROUGE-L={test_metrics['rouge_l_mean']:.4f}")
    print(f"Saved: {args.reports / 'nlg_mt5.json'}")


if __name__ == "__main__":
    main()
