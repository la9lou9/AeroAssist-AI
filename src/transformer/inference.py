
"""Inference interface for AeroAssist Pointer Transformer."""

import time

from pathlib import Path

import torch

from tokenizers import Tokenizer

from src.transformer.model_v2 import PointerTransformer

from src.transformer.train import (
    ROOT,
    format_input,
    MAX_SRC,
    MAX_TGT
)

from src.transformer.train_v2 import generate


DEFAULT_MODEL_DIR = (
    ROOT / "models/aeroassist-transformer-v2-10k-cpu"
)


class TransformerGenerator:

    def __init__(self, model_dir=None, threads=2):

        self.model_dir = Path(
            model_dir or DEFAULT_MODEL_DIR
        )

        self.device = torch.device("cpu")

        self.threads = threads

        self.model = None
        self.tokenizer = None

    def load(self):

        if self.model is not None:
            return

        model_path = self.model_dir / "model.pt"

        tokenizer_path = (
            self.model_dir / "tokenizer.json"
        )

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if not tokenizer_path.is_file():

            raise FileNotFoundError(
                f"Tokenizer not found: {tokenizer_path}"
            )

        torch.set_num_threads(self.threads)

        tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        config = checkpoint["config"]

        if (
            tokenizer.get_vocab_size()
            != config["vocab_size"]
        ):

            raise ValueError(
                "Tokenizer and model vocabulary mismatch."
            )

        if (
            config["max_src"] != MAX_SRC
            or config["max_tgt"] != MAX_TGT
        ):

            raise ValueError(
                "Unsupported sequence configuration."
            )

        model = PointerTransformer(
            **config
        ).to(self.device)

        model.load_state_dict(
            checkpoint["model_state"]
        )

        model.eval()

        self.tokenizer = tokenizer
        self.model = model

        print(
            f"Transformer loaded: {self.model_dir}",
            flush=True
        )

    def count_tokens(self, question, context):

        self.load()

        text = format_input({
            "question": question,
            "context": context
        })

        return len(
            self.tokenizer.encode(text).ids
        ) + 2

    def fits(self, question, context):

        return (
            self.count_tokens(question, context)
            <= MAX_SRC
        )

    def generate(self, question, context):

        question = question.strip()
        context = context.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        if not context:

            raise ValueError(
                "Context cannot be empty."
            )

        self.load()

        if not self.fits(question, context):

            raise ValueError(
                "Input exceeds the context window."
            )

        start = time.perf_counter()

        answer = generate(
            self.model,
            self.tokenizer,
            question,
            context,
            self.device
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        return {
            "text": answer,
            "model": self.model_dir.name,
            "device": str(self.device),
            "input_tokens": self.count_tokens(
                question,
                context
            ),
            "latency_ms": round(latency, 2)
        }
