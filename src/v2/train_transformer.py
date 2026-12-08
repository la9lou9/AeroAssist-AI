"""Fine-tune a Tunisian/Arabic BERT encoder on the four NLU tasks.

The default checkpoint is MARBERTv2, a strong Arabic-dialect encoder.  A single
shared encoder feeds four task heads; batches from the four tasks are
interleaved so the encoder does not forget earlier tasks.  The model is small
enough for a 4 GB GPU with fp16 and sequence length 96.

Usage::

    python -m src.v2.train_transformer --epochs 2
    python -m src.v2.train_transformer --limit-train 2000 --epochs 1  # smoke test
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, TASKS, read_jsonl, write_json
from src.v2.preprocess import Preprocessor

MAX_LEN = 96


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TaskDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[str],
        tokenizer,
        label_to_id: dict[str, int],
        max_len: int = MAX_LEN,
    ):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.labels = [label_to_id[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index],
        }


def collate(batch):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.tensor([item["labels"] for item in batch], dtype=torch.long)
    for index, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[index, :length] = torch.tensor(item["attention_mask"], dtype=torch.long)
    return input_ids, attention_mask, labels


class MultiTaskClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: dict[str, int], dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(hidden, count) for task, count in num_labels.items()}
        )

    def forward(self, task: str, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.heads[task](self.dropout(pooled))


def load_task(task: str, split: str, processed: Path, limit: int | None = None):
    rows = read_jsonl(processed / split / f"{task}.jsonl")
    if limit and split == "train":
        rows = rows[:limit]
    return [row["text"] for row in rows], [row["label"] for row in rows]


@torch.no_grad()
def evaluate(model, loader, task: str, device) -> tuple[list[int], list[int]]:
    model.eval()
    expected: list[int] = []
    predicted: list[int] = []
    for input_ids, attention_mask, labels in loader:
        logits = model(
            task,
            input_ids.to(device),
            attention_mask.to(device),
        )
        predicted.extend(logits.argmax(dim=-1).cpu().tolist())
        expected.extend(labels.tolist())
    return expected, predicted


def metrics(expected: list[str], predicted: list[str], labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(expected, predicted, labels=labels, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            expected, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="UBC-NLP/MARBERTv2")
    parser.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    parser.add_argument("--smoke", action="store_true", help="Evaluate on 200 test rows only.")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; model: {args.model}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    processor = Preprocessor("norm")
    train: dict[str, tuple[list[str], list[str]]] = {}
    validation: dict[str, tuple[list[str], list[str]]] = {}
    test: dict[str, tuple[list[str], list[str]]] = {}

    for task in args.tasks:
        texts, labels = load_task(task, "train", args.processed, args.limit_train)
        train[task] = ([processor(text) for text in texts], labels)
        texts, labels = load_task(task, "validation", args.processed)
        validation[task] = ([processor(text) for text in texts], labels)
        texts, labels = load_task(task, "test", args.processed)
        if args.smoke:
            texts, labels = texts[:200], labels[:200]
        test[task] = ([processor(text) for text in texts], labels)

    label_lists = {
        task: sorted(set(train[task][1]) | set(validation[task][1]) | set(test[task][1]))
        for task in args.tasks
    }
    label_to_id = {task: {label: index for index, label in enumerate(labels)} for task, labels in label_lists.items()}
    num_labels = {task: len(labels) for task, labels in label_lists.items()}

    loaders = {}
    for task in args.tasks:
        loaders[task] = DataLoader(
            TaskDataset(*train[task], tokenizer, label_to_id[task]),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
            drop_last=False,
        )

    validation_loaders = {
        task: DataLoader(
            TaskDataset(*validation[task], tokenizer, label_to_id[task]),
            batch_size=args.batch_size * 2,
            shuffle=False,
            collate_fn=collate,
        )
        for task in args.tasks
    }
    test_loaders = {
        task: DataLoader(
            TaskDataset(*test[task], tokenizer, label_to_id[task]),
            batch_size=args.batch_size * 2,
            shuffle=False,
            collate_fn=collate,
        )
        for task in args.tasks
    }

    model = MultiTaskClassifier(args.model, num_labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = max(1, sum(len(loader) for loader in loaders.values()) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    class_weights = {}
    for task, (_, labels) in train.items():
        counts = np.bincount([label_to_id[task][label] for label in labels], minlength=num_labels[task])
        weights = 1.0 / np.maximum(counts, 1)
        weights = weights / weights.mean()
        class_weights[task] = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = {task: nn.CrossEntropyLoss(weight=class_weights[task]) for task in args.tasks}
    best_average = -math.inf
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        iterators = {task: iter(loader) for task, loader in loaders.items()}
        active = dict(iterators)
        total_loss = 0.0
        steps = 0
        while active:
            for task in list(active):
                batch = next(active[task], None)
                if batch is None:
                    del active[task]
                    continue
                input_ids, attention_mask, labels = batch
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    logits = model(task, input_ids.to(device), attention_mask.to(device))
                    loss = criterion[task](logits, labels.to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += float(loss.item())
                steps += 1

        epoch_metrics = {}
        for task in args.tasks:
            expected, predicted = evaluate(model, validation_loaders[task], task, device)
            expected_labels = [label_lists[task][index] for index in expected]
            predicted_labels = [label_lists[task][index] for index in predicted]
            epoch_metrics[task] = metrics(expected_labels, predicted_labels, label_lists[task])
            print(
                f"  epoch {epoch} {task}: val macro-F1={epoch_metrics[task]['macro_f1']:.4f} "
                f"acc={epoch_metrics[task]['accuracy']:.4f}",
                flush=True,
            )
        average = float(np.mean([epoch_metrics[task]["macro_f1"] for task in args.tasks]))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, steps),
                "validation": epoch_metrics,
                "average_macro_f1": average,
                "seconds": time.perf_counter() - started,
            }
        )
        print(f"  epoch {epoch}: average val macro-F1={average:.4f}", flush=True)
        if average > best_average:
            best_average = average
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    report: dict[str, object] = {
        "model": args.model,
        "device": str(device),
        "epochs": args.epochs,
        "limit_train": args.limit_train,
        "history": history,
        "tasks": {},
    }
    for task in args.tasks:
        expected, predicted = evaluate(model, test_loaders[task], task, device)
        expected_labels = [label_lists[task][index] for index in expected]
        predicted_labels = [label_lists[task][index] for index in predicted]
        report["tasks"][task] = metrics(expected_labels, predicted_labels, label_lists[task])
        print(
            f"TEST {task}: macro-F1={report['tasks'][task]['macro_f1']:.4f} "
            f"acc={report['tasks'][task]['accuracy']:.4f}",
            flush=True,
        )

    safe_model_name = args.model.replace("/", "__")
    output = args.models / "transformer" / f"{safe_model_name}_multitask.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": args.model,
            "labels": label_lists,
            "max_len": MAX_LEN,
            "preprocessing": "norm",
        },
        output,
    )
    report["model_path"] = str(output)
    write_json(args.reports / "nlu_transformer.json", report)
    print(f"Saved: {args.reports / 'nlu_transformer.json'}")


if __name__ == "__main__":
    main()
