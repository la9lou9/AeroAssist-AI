"""NER baselines: CRF features and MARBERT token classification.

Both models consume the BIO file produced by :mod:`src.v2.prepare` and are
evaluated with entity-level seqeval metrics on the untouched test split.

Usage::

    python -m src.v2.train_ner --method crf
    python -m src.v2.train_ner --method transformer --epochs 2
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pycrfsuite
import torch
from seqeval.metrics import classification_report as seq_report
from seqeval.metrics import f1_score as seq_f1
from seqeval.metrics import precision_score as seq_precision
from seqeval.metrics import recall_score as seq_recall
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, read_jsonl, write_json

MAX_LEN = 128


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_ner(split: str, processed: Path) -> list[dict]:
    return read_jsonl(processed / split / "ner.jsonl")


def shape(word: str) -> str:
    result = []
    for char in word:
        if char.isdigit():
            result.append("d")
        elif char.isupper():
            result.append("X")
        elif char.islower():
            result.append("x")
        elif "\u0600" <= char <= "\u06ff":
            result.append("A")
        else:
            result.append(char)
    return "".join(result)[:12]


def word_features(tokens: list[str], index: int) -> dict[str, object]:
    word = tokens[index]
    lower = word.casefold()
    features: dict[str, object] = {
        "bias": 1.0,
        "word": lower,
        "shape": shape(word),
        "is_digit": word.isdigit(),
        "is_arabic": any("\u0600" <= char <= "\u06ff" for char in word),
        "is_latin": any("a" <= char.casefold() <= "z" for char in word),
        "prefix1": lower[:1],
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "suffix1": lower[-1:],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
    }
    for offset in (-2, -1, 1, 2):
        neighbour = index + offset
        key = f"{'prev' if offset < 0 else 'next'}{abs(offset)}"
        features[key] = tokens[neighbour].casefold() if 0 <= neighbour < len(tokens) else "<PAD>"
    if index == 0:
        features["BOS"] = True
    if index == len(tokens) - 1:
        features["EOS"] = True
    return features


def entity_metrics(expected: list[list[str]], predicted: list[list[str]], labels: list[str]) -> dict:
    report = seq_report(expected, predicted, output_dict=True, zero_division=0)
    # seqeval reports entity types (DATE, GATE, ...) rather than BIO tags.
    entity_labels = sorted(
        {label.split("-", 1)[1] for label in labels if "-" in label}
    )
    per_label = {
        label: report[label]
        for label in entity_labels
        if label in report
    }
    flat_expected = [tag for sequence in expected for tag in sequence]
    flat_predicted = [tag for sequence in predicted for tag in sequence]
    return {
        "entity_precision": float(seq_precision(expected, predicted, zero_division=0)),
        "entity_recall": float(seq_recall(expected, predicted, zero_division=0)),
        "entity_f1": float(seq_f1(expected, predicted, zero_division=0)),
        "per_entity": per_label,
        "tag_confusion_matrix": confusion_matrix(
            flat_expected, flat_predicted, labels=labels
        ).tolist(),
        "labels": labels,
        "classification_report": report,
    }


def train_crf(processed: Path, models: Path, limit_train: int | None = None) -> dict:
    train = load_ner("train", processed)
    if limit_train:
        train = train[:limit_train]
    validation = load_ner("validation", processed)
    test = load_ner("test", processed)

    trainer = pycrfsuite.Trainer(verbose=False)
    for row in train:
        tokens = [token["text"] for token in row["tokens"]]
        trainer.append(
            [word_features(tokens, index) for index in range(len(tokens))],
            row["tags"],
        )
    trainer.set_params(
        {
            "c1": 0.1,
            "c2": 0.1,
            "max_iterations": 120,
            "feature.possible_transitions": True,
        }
    )
    output = models / "ner" / "crf.crfsuite"
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    trainer.train(str(output))
    train_seconds = time.perf_counter() - started

    tagger = pycrfsuite.Tagger()
    tagger.open(str(output))

    def predict(rows: list[dict]) -> list[list[str]]:
        predictions = []
        for row in rows:
            tokens = [token["text"] for token in row["tokens"]]
            predictions.append(
                tagger.tag([word_features(tokens, index) for index in range(len(tokens))])
            )
        return predictions

    validation_expected = [row["tags"] for row in validation]
    validation_predicted = predict(validation)
    test_expected = [row["tags"] for row in test]
    test_predicted = predict(test)
    labels = sorted({tag for row in train for tag in row["tags"]})

    return {
        "method": "crf",
        "model_path": str(output),
        "train_seconds": train_seconds,
        "validation": entity_metrics(validation_expected, validation_predicted, labels),
        "test": entity_metrics(test_expected, test_predicted, labels),
    }


class NerDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, tag_to_id: dict[str, int], max_len: int = MAX_LEN):
        self.examples = []
        for row in rows:
            words = [token["text"] for token in row["tokens"]]
            encoding = tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_len,
                padding=False,
            )
            word_ids = encoding.word_ids()
            labels = [-100] * len(encoding["input_ids"])
            previous = None
            for index, word_id in enumerate(word_ids):
                if word_id is None or word_id == previous:
                    previous = word_id
                    continue
                labels[index] = tag_to_id[row["tags"][word_id]]
                previous = word_id
            self.examples.append(
                {
                    "input_ids": encoding["input_ids"],
                    "attention_mask": encoding["attention_mask"],
                    "labels": labels,
                    "words": words,
                    "gold": row["tags"],
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


def ner_collate(batch):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for index, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[index, :length] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long)
    return input_ids, attention_mask, labels, batch


@torch.no_grad()
def predict_transformer(model, loader, id_to_tag: dict[int, str], device) -> tuple[list[list[str]], list[list[str]]]:
    model.eval()
    expected: list[list[str]] = []
    predicted: list[list[str]] = []
    for input_ids, attention_mask, labels, batch in loader:
        logits = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        ).logits
        predictions = logits.argmax(dim=-1).cpu().tolist()
        for row_index, item in enumerate(batch):
            word_ids = []
            # Re-tokenise is avoided: the dataset stores subword-to-word mapping
            # indirectly through the tokenizer only at construction time.  The
            # first subword of each word is recovered from the first non -100
            # label position, which is exactly where the gold tag was placed.
            predicted_tags = ["O"] * len(item["words"])
            gold_tags = list(item["gold"])
            for position, gold_label in enumerate(labels[row_index].tolist()):
                if gold_label == -100:
                    continue
                word_index = len(word_ids)
                word_ids.append(position)
                if word_index < len(predicted_tags):
                    predicted_tags[word_index] = id_to_tag[predictions[row_index][position]]
            if len(predicted_tags) < len(gold_tags):
                predicted_tags.extend(["O"] * (len(gold_tags) - len(predicted_tags)))
            expected.append(gold_tags)
            predicted.append(predicted_tags[: len(gold_tags)])
    return expected, predicted


def train_transformer(
    processed: Path,
    models: Path,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    limit_train: int | None,
) -> dict:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train = load_ner("train", processed)
    validation = load_ner("validation", processed)
    test = load_ner("test", processed)
    if limit_train:
        train = train[:limit_train]

    tags = sorted({tag for row in train for tag in row["tags"]})
    tag_to_id = {tag: index for index, tag in enumerate(tags)}
    id_to_tag = {index: tag for tag, index in tag_to_id.items()}

    train_loader = DataLoader(
        NerDataset(train, tokenizer, tag_to_id),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ner_collate,
    )
    validation_loader = DataLoader(
        NerDataset(validation, tokenizer, tag_to_id),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=ner_collate,
    )
    test_loader = DataLoader(
        NerDataset(test, tokenizer, tag_to_id),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=ner_collate,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(tags),
        id2label=id_to_tag,
        label2id=tag_to_id,
        ignore_mismatched_sizes=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    best_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        for input_ids, attention_mask, labels, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                ).logits
                loss = loss_function(logits.view(-1, len(tags)), labels.view(-1).to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        expected, predicted = predict_transformer(model, validation_loader, id_to_tag, device)
        validation_f1 = float(seq_f1(expected, predicted, zero_division=0))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, len(train_loader)),
                "validation_entity_f1": validation_f1,
                "seconds": time.perf_counter() - started,
            }
        )
        print(
            f"  epoch {epoch}: loss={history[-1]['train_loss']:.4f} "
            f"val entity-F1={validation_f1:.4f}",
            flush=True,
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    expected, predicted = predict_transformer(model, test_loader, id_to_tag, device)
    output = models / "ner" / f"{model_name.replace('/', '__')}_ner.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": model_name,
            "tags": tags,
            "max_len": MAX_LEN,
        },
        output,
    )
    return {
        "method": "transformer",
        "model_name": model_name,
        "model_path": str(output),
        "history": history,
        "validation_entity_f1": best_f1,
        "test": entity_metrics(expected, predicted, tags),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["crf", "transformer", "both"], default="both")
    parser.add_argument("--model", default="UBC-NLP/MARBERTv2")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    args = parser.parse_args()

    report: dict[str, object] = {"dataset": str(args.processed), "methods": {}}
    if args.method in ("crf", "both"):
        print("Training CRF...", flush=True)
        report["methods"]["crf"] = train_crf(args.processed, args.models, args.limit_train)
        print(
            f"CRF test entity-F1={report['methods']['crf']['test']['entity_f1']:.4f}",
            flush=True,
        )
    if args.method in ("transformer", "both"):
        print("Training transformer NER...", flush=True)
        report["methods"]["transformer"] = train_transformer(
            args.processed,
            args.models,
            args.model,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            args.limit_train,
        )
        print(
            f"Transformer test entity-F1="
            f"{report['methods']['transformer']['test']['entity_f1']:.4f}",
            flush=True,
        )

    write_json(args.reports / "ner_comparison.json", report)
    print(f"Saved: {args.reports / 'ner_comparison.json'}")


if __name__ == "__main__":
    main()
