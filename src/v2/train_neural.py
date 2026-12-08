"""Train small BiLSTM/CNN classifiers on the V2 task subsets.

These models are deliberately lightweight: they provide the neural baseline
required by the roadmap and can run on a 4 GB GPU.  MARBERT fine-tuning lives
in :mod:`src.v2.train_transformer`.

Usage::

    python -m src.v2.train_neural --tasks intent topic
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.v2.data import MODELS_V2, PROCESSED_V2, REPORTS_V2, TASKS, read_jsonl, write_json
from src.v2.preprocess import Preprocessor
from src.v2.text import tokenize_with_offsets

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 96


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Vocabulary:
    def __init__(self, tokens: list[list[str]], min_freq: int = 1, max_size: int = 60_000):
        counts = collections.Counter(token for row in tokens for token in row)
        self.itos = [PAD, UNK] + [
            token for token, count in counts.most_common(max_size) if count >= min_freq
        ]
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(token, 1) for token in tokens][:MAX_LEN]

    def __len__(self) -> int:
        return len(self.itos)


def tokenize(text: str) -> list[str]:
    return [str(token["text"]).casefold() for token in tokenize_with_offsets(text)]


class ClassificationDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[str], vocab: Vocabulary, label_to_id: dict[str, int]):
        self.sequences = [vocab.encode(tokenize(text)) for text in texts]
        self.labels = [label_to_id[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        sequence = self.sequences[index]
        return (
            torch.tensor(sequence, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def collate(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([max(1, len(sequence)) for sequence in sequences], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, lengths, torch.stack(labels)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, classes: int, embedding_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden,
            batch_first=True,
            bidirectional=True,
            num_layers=1,
        )
        self.attention = nn.Linear(hidden * 2, 1)
        self.classifier = nn.Linear(hidden * 2, classes)

    def forward(self, tokens, lengths):
        mask = tokens.ne(0)
        values = self.dropout(self.embedding(tokens))
        values, _ = self.lstm(values)
        scores = self.attention(values).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (values * weights).sum(dim=1)
        return self.classifier(self.dropout(pooled))


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, classes: int, embedding_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, 128, kernel_size) for kernel_size in (2, 3, 4, 5)]
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(128 * 4, classes)

    def forward(self, tokens, lengths):
        values = self.embedding(tokens).transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            activated = torch.relu(convolution(values))
            pooled.append(activated.max(dim=-1).values)
        return self.classifier(self.dropout(torch.cat(pooled, dim=-1)))


def evaluate(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    expected: list[int] = []
    predicted: list[int] = []
    with torch.no_grad():
        for tokens, lengths, labels in loader:
            logits = model(tokens.to(device), lengths.to(device))
            predicted.extend(logits.argmax(dim=-1).cpu().tolist())
            expected.extend(labels.tolist())
    return expected, predicted


def load_task(task: str, split: str, processed: Path) -> tuple[list[str], list[str]]:
    rows = read_jsonl(processed / split / f"{task}.jsonl")
    return [row["text"] for row in rows], [row["label"] for row in rows]


def train_task(
    task: str,
    architecture: str,
    processed: Path,
    models_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> dict:
    train_text, train_labels = load_task(task, "train", processed)
    validation_text, validation_labels = load_task(task, "validation", processed)
    test_text, test_labels = load_task(task, "test", processed)

    processor = Preprocessor("norm_stem")
    train_text = [processor(text) for text in train_text]
    validation_text = [processor(text) for text in validation_text]
    test_text = [processor(text) for text in test_text]

    vocab = Vocabulary([tokenize(text) for text in train_text])
    labels = sorted(set(train_labels))
    label_to_id = {label: index for index, label in enumerate(labels)}

    train_loader = DataLoader(
        ClassificationDataset(train_text, train_labels, vocab, label_to_id),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        ClassificationDataset(validation_text, validation_labels, vocab, label_to_id),
        batch_size=batch_size,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        ClassificationDataset(test_text, test_labels, vocab, label_to_id),
        batch_size=batch_size,
        collate_fn=collate,
    )

    if architecture == "bilstm":
        model = BiLSTM(len(vocab), len(labels)).to(device)
    elif architecture == "cnn":
        model = TextCNN(len(vocab), len(labels)).to(device)
    else:
        raise ValueError(architecture)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        for tokens, lengths, batch_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens.to(device), lengths.to(device))
            loss = criterion(logits, batch_labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)

        expected, predicted = evaluate(model, validation_loader, device)
        macro_f1 = f1_score(expected, predicted, average="macro", zero_division=0)
        accuracy = accuracy_score(expected, predicted)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader.dataset),
                "validation_macro_f1": float(macro_f1),
                "validation_accuracy": float(accuracy),
                "seconds": time.perf_counter() - started,
            }
        )
        print(
            f"    epoch {epoch}: loss={history[-1]['train_loss']:.4f} "
            f"val macro-F1={macro_f1:.4f} acc={accuracy:.4f}",
            flush=True,
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    expected, predicted = evaluate(model, test_loader, device)
    expected_labels = [labels[index] for index in expected]
    predicted_labels = [labels[index] for index in predicted]
    test_metrics = {
        "accuracy": float(accuracy_score(expected_labels, predicted_labels)),
        "macro_f1": float(f1_score(expected_labels, predicted_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(expected_labels, predicted_labels, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            expected_labels, predicted_labels, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(expected_labels, predicted_labels, labels=labels).tolist(),
        "labels": labels,
    }

    output = models_dir / "neural" / f"{task}_{architecture}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.itos,
            "labels": labels,
            "architecture": architecture,
            "preprocessing": "norm_stem",
            "max_len": MAX_LEN,
        },
        output,
    )
    return {
        "architecture": architecture,
        "preprocessing": "norm_stem",
        "labels": labels,
        "history": history,
        "validation_best_macro_f1": best_f1,
        "test": test_metrics,
        "model_path": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    parser.add_argument("--architectures", nargs="*", default=["bilstm", "cnn"], choices=["bilstm", "cnn"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    report: dict[str, object] = {"device": str(device), "tasks": {}}
    for task in args.tasks:
        print(f"\n=== {task} ===", flush=True)
        task_report = {}
        for architecture in args.architectures:
            print(f"  {architecture}", flush=True)
            result = train_task(
                task,
                architecture,
                args.processed,
                args.models,
                args.epochs,
                args.batch_size,
                args.learning_rate,
                device,
            )
            print(
                f"    TEST macro-F1={result['test']['macro_f1']:.4f} "
                f"acc={result['test']['accuracy']:.4f}",
                flush=True,
            )
            task_report[architecture] = result
        report["tasks"][task] = task_report

    write_json(args.reports / "nlu_neural.json", report)
    print(f"\nSaved: {args.reports / 'nlu_neural.json'}")


if __name__ == "__main__":
    main()
