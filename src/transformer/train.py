
"""Train AeroAssist Transformer from scratch."""

import argparse
import json
import random

from pathlib import Path

import torch

from torch import nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder

from src.transformer.model import AeroTransformer


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/training/derja_qa"

OUTPUT_DIR = ROOT / "models/aeroassist-transformer"

PAD = 0
BOS = 1
EOS = 2
UNK = 3

MAX_SRC = 512
MAX_TGT = 128


def load_records(split):

    path = DATA_DIR / f"{split}.jsonl"

    with path.open(encoding="utf-8-sig") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def format_input(record):

    return (
        f"Question:\n{record['question']}\n"
        f"Context:\n{record['context']}"
    )


def train_tokenizer(records):

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteDecoder()

    trainer = BpeTrainer(
        vocab_size=2048,
        min_frequency=2,
        special_tokens=[
            "[PAD]",
            "[BOS]",
            "[EOS]",
            "[UNK]"
        ],
        initial_alphabet=ByteLevel.alphabet()
    )

    def corpus():

        for record in records:

            yield format_input(record)

            yield record["answer"]

    tokenizer.train_from_iterator(
        corpus(),
        trainer=trainer
    )

    for token, expected in [
        ("[PAD]", PAD),
        ("[BOS]", BOS),
        ("[EOS]", EOS),
        ("[UNK]", UNK)
    ]:

        assert tokenizer.token_to_id(token) == expected

    return tokenizer


def encode_text(tokenizer, text, max_length):

    ids = tokenizer.encode(text).ids

    if len(ids) + 2 > max_length:

        raise ValueError(
            "Sequence exceeds maximum length."
        )

    return torch.tensor(
        [BOS] + ids + [EOS],
        dtype=torch.long
    )


def prepare_dataset(records, tokenizer):

    dataset = []

    for record in records:

        source = encode_text(
            tokenizer,
            format_input(record),
            MAX_SRC
        )

        target = encode_text(
            tokenizer,
            record["answer"],
            MAX_TGT
        )

        dataset.append((source, target))

    return dataset


def collate_batch(batch):

    sources, targets = zip(*batch)

    sources = pad_sequence(
        sources,
        batch_first=True,
        padding_value=PAD
    )

    targets = pad_sequence(
        targets,
        batch_first=True,
        padding_value=PAD
    )

    return sources, targets


def run_epoch(
    model,
    loader,
    device,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD,
        reduction="sum"
    )

    total_loss = 0.0
    total_tokens = 0

    with torch.set_grad_enabled(training):

        for step, (src, tgt) in enumerate(
            loader, start=1
        ):

            src = src.to(device)
            tgt = tgt.to(device)

            # Teacher forcing.

            decoder_input = tgt[:, :-1]

            expected_output = tgt[:, 1:]

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(
                src,
                decoder_input
            )

            loss_sum = criterion(
                logits.reshape(
                    -1, logits.size(-1)
                ),
                expected_output.reshape(-1)
            )

            token_count = (
                expected_output != PAD
            ).sum().item()

            loss = loss_sum / token_count

            if training:

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += token_count

            if training and step % 25 == 0:

                print(
                    f"  Batch {step}/{len(loader)}"
                    f" | Loss: {loss.item():.4f}",
                    flush=True
                )

    return total_loss / total_tokens


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    question,
    context,
    device
):

    model.eval()

    source_text = format_input({
        "question": question,
        "context": context
    })

    src = encode_text(
        tokenizer,
        source_text,
        MAX_SRC
    ).unsqueeze(0).to(device)

    memory, src_pad = model.encode(src)

    tokens = [BOS]

    for _ in range(MAX_TGT - 1):

        tgt = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=device
        )

        logits = model.decode(
            tgt,
            memory,
            src_pad
        )

        next_logits = logits[0, -1].clone()

        # Prevent invalid special-token generation.

        next_logits[PAD] = float("-inf")
        next_logits[BOS] = float("-inf")
        next_logits[UNK] = float("-inf")

        next_token = next_logits.argmax().item()

        if next_token == EOS:

            break

        tokens.append(next_token)

    return tokenizer.decode(
        tokens,
        skip_special_tokens=True
    ).strip()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.threads
    ) < 1:

        parser.error(
            "All numeric arguments must be positive."
        )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        parser.error("CUDA is unavailable.")

    device = torch.device(
        "cuda"
        if (
            args.device != "cpu"
            and torch.cuda.is_available()
        )
        else "cpu"
    )

    torch.manual_seed(42)
    random.seed(42)

    torch.set_num_threads(args.threads)

    output = (
        OUTPUT_DIR.parent
        / "aeroassist-transformer-smoke"
        if args.smoke
        else OUTPUT_DIR
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    train_records = load_records("train")

    validation_records = load_records("validation")

    print("===== AEROASSIST TRANSFORMER =====")

    print(f"Device: {device}")

    print("\nTraining our BPE tokenizer...")

    # Learn vocabulary using training data only.

    tokenizer = train_tokenizer(train_records)

    tokenizer.save(
        str(output / "tokenizer.json")
    )

    if args.smoke:

        train_records = train_records[:32]

        validation_records = validation_records[:16]

    train_data = prepare_dataset(
        train_records,
        tokenizer
    )

    validation_data = prepare_dataset(
        validation_records,
        tokenizer
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0
    )

    config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_id": PAD,
        "d": 128,
        "heads": 4,
        "ff": 384,
        "layers": 2,
        "dropout": 0.1,
        "max_src": MAX_SRC,
        "max_tgt": MAX_TGT
    }

    model = AeroTransformer(
        **config
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Vocabulary: {config['vocab_size']}")

    print(f"Parameters: {parameters:,}")

    print(f"Training examples: {len(train_data)}")

    print(
        f"Validation examples: {len(validation_data)}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01
    )

    history = []

    best_loss = float("inf")

    patience = 6
    no_improvement = 0

    epochs = 2 if args.smoke else args.epochs

    initial_loss = run_epoch(
        model,
        validation_loader,
        device
    )

    print(
        f"\nInitial validation loss: "
        f"{initial_loss:.4f}"
    )

    print("\n===== TRAINING =====")

    for epoch in range(1, epochs + 1):

        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        val_loss = run_epoch(
            model,
            validation_loader,
            device
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss
        }

        history.append(record)

        print(
            f"Epoch {epoch}/{epochs}"
            f" | Train: {train_loss:.4f}"
            f" | Validation: {val_loss:.4f}",
            flush=True
        )

        if val_loss < best_loss:

            best_loss = val_loss

            no_improvement = 0

            torch.save({
                "config": config,
                "model_state": model.state_dict()
            }, output / "model.pt")

            print("Best model saved.")

        else:

            no_improvement += 1

        report = {
            "config": config,
            "parameters": parameters,
            "device": str(device),
            "initial_validation_loss": initial_loss,
            "best_validation_loss": best_loss,
            "smoke": args.smoke,
            "history": history
        }

        (output / "training_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        if no_improvement >= patience:

            print("Early stopping.")

            break

    checkpoint = torch.load(
        output / "model.pt",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print("\n===== GENERATION EXAMPLES =====")

    for record in validation_records[:3]:

        prediction = generate(
            model,
            tokenizer,
            record["question"],
            record["context"],
            device
        )

        print("\nContext:", record["context"])

        print("Question:", record["question"])

        print("Expected:", record["answer"])

        print("Generated:", prediction)

    print("\n===== TRAINING COMPLETED =====")

    print(f"Best validation loss: {best_loss:.4f}")

    print(f"Saved model: {output / 'model.pt'}")


if __name__ == "__main__":

    main()
