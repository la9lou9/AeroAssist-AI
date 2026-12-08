
"""Train AeroAssist Pointer Transformer V2."""

import argparse
import json
import random
import math

import torch

from torch.utils.data import DataLoader

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from tokenizers.pre_tokenizers import (
    ByteLevel,
    Digits,
    Sequence
)

from tokenizers.decoders import (
    ByteLevel as ByteDecoder
)

from src.transformer.model_v2 import (
    PointerTransformer
)

from src.transformer.train import (
    ROOT,
    BOS,
    EOS,
    PAD,
    UNK,
    MAX_SRC,
    MAX_TGT,
    load_records,
    format_input,
    encode_text,
    prepare_dataset,
    collate_batch,
    run_epoch
)


OUTPUT_DIR = (
    ROOT / "models/aeroassist-transformer-v2"
)


def train_tokenizer(records):

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    # Prevent BPE from merging entire numbers.

    tokenizer.pre_tokenizer = Sequence([
        Digits(individual_digits=True),
        ByteLevel(add_prefix_space=False)
    ])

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

        assert tokenizer.token_to_id(
            token
        ) == expected

    return tokenizer


@torch.no_grad()
def generate(
    model,
    tokenizer,
    question,
    context,
    device
):

    model.eval()

    text = format_input({
        "question": question,
        "context": context
    })

    src = encode_text(
        tokenizer,
        text,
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

        log_probs = model.decode(
            tgt,
            memory,
            src_pad,
            src
        )

        next_logits = log_probs[0, -1].clone()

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


def evaluate_generation(
    model,
    tokenizer,
    records,
    device
):

    from src.transformer.evaluate import (
        normalize,
        extract_fact_values,
        calculate_metrics
    )

    import time

    rows = []

    for record in records:

        start = time.perf_counter()

        prediction = generate(
            model,
            tokenizer,
            record["question"],
            record["context"],
            device
        )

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

        rows.append({
            "id": record["id"],
            "question": record["question"],
            "context": record["context"],
            "expected_answer": expected,
            "prediction": prediction,
            "exact_match": (
                normalize(expected)
                == normalize(prediction)
            ),
            "expected_values": sorted(
                expected_values
            ),
            "predicted_values": sorted(
                predicted_values
            ),
            "fact_value_match": (
                expected_values == predicted_values
            ),
            "extra_values": sorted(
                predicted_values - expected_values
            ),
            "latency_ms": latency_ms
        })

    return {
        "metrics": calculate_metrics(rows),
        "predictions": rows
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=30
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )

    parser.add_argument(
        "--threads", type=int, default=2
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "directml"],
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
            "Numeric arguments must be positive."
        )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        parser.error("CUDA unavailable.")

    if args.device == "directml":
        import torch_directml
        device = torch_directml.device()
        print("GPU:", torch_directml.device_name(0))
    else:
        device = torch.device(
            "cuda"
            if args.device != "cpu" and torch.cuda.is_available()
            else "cpu"
        )

    torch.manual_seed(42)
    random.seed(42)

    torch.set_num_threads(args.threads)

    output = (
        OUTPUT_DIR.parent
        / "aeroassist-transformer-v2-smoke"
        if args.smoke
        else OUTPUT_DIR
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    train_records = load_records("train")

    val_records = load_records("validation")

    tokenizer = train_tokenizer(
        train_records
    )

    tokenizer.save(
        str(output / "tokenizer.json")
    )

    print("Tokenizer test:")

    for text in [
        "DX1014",
        "DX1020",
        "28 kg",
        "11 kg",
        "09:30"
    ]:

        encoded = tokenizer.encode(text)

        print(text, "->", encoded.tokens)

        assert tokenizer.decode(
            encoded.ids
        ) == text

    if args.smoke:

        train_records = train_records[:32]

        val_records = val_records[:16]

    train_data = prepare_dataset(
        train_records,
        tokenizer
    )

    val_data = prepare_dataset(
        val_records,
        tokenizer
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch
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

    model = PointerTransformer(
        **config
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
        foreach=False
    )

    print("\n===== POINTER TRANSFORMER V2 =====")

    print(f"Device: {device}")

    print(f"Parameters: {parameters:,}")

    print(f"Training examples: {len(train_data)}")

    print(f"Validation examples: {len(val_data)}")

    best_loss = float("inf")

    patience = 6

    no_improvement = 0

    history = []

    epochs = 2 if args.smoke else args.epochs

    for epoch in range(1, epochs + 1):

        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader,
            device
        )

        if not math.isfinite(val_loss):

            raise RuntimeError(
                "Non-finite validation loss."
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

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
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()}
            }, output / "model.pt")

            print("Best V2 model saved.")

        else:

            no_improvement += 1

        report = {
            "architecture": "PointerTransformer",
            "config": config,
            "parameters": parameters,
            "best_validation_loss": best_loss,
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
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print("\n===== VALIDATION GENERATION =====")

    evaluation = evaluate_generation(
        model,
        tokenizer,
        val_records,
        device
    )

    (output / "validation_report.json").write_text(
        json.dumps(
            evaluation,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(json.dumps(
        evaluation["metrics"],
        indent=2
    ))

    for row in evaluation["predictions"][:5]:

        print("\nQuestion:", row["question"])

        print("Context:", row["context"])

        print("Expected:", row["expected_answer"])

        print("Generated:", row["prediction"])

    print("\n===== V2 TRAINING COMPLETED =====")

    print(f"Output: {output}")


if __name__ == "__main__":

    main()
