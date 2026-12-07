
"""Multilingual E5 embedding model."""

import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from src.rag.settings import CACHE_DIR


class EmbeddingModel:

    def __init__(self, config):

        self.config = config

        self.model_id = config["model_id"]

        self.dimension = config["dimension"]

        self.batch_size = config["batch_size"]

        self.max_length = config["max_length"]

        self.model = None

        self.tokenizer = None

        self.device = None

    def load(self):

        if self.model is not None:

            return

        import torch

        from transformers import (
            AutoTokenizer,
            AutoModel
        )

        torch.set_num_threads(
            self.config["cpu_threads"]
        )

        self.device = torch.device(
            self.config["device"]
        )

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):

            raise RuntimeError(
                "Configured CUDA device is unavailable."
            )

        print(
            f"Loading embedding model: {self.model_id}",
            flush=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir=str(CACHE_DIR),
            use_fast=True
        )

        if not self.tokenizer.is_fast:

            raise ValueError(
                "A fast tokenizer is required for offsets."
            )

        self.model = AutoModel.from_pretrained(
            self.model_id,
            cache_dir=str(CACHE_DIR)
        )

        self.model.to(self.device)

        self.model.eval()

        if self.model.config.hidden_size != self.dimension:

            self.model = None

            raise ValueError(
                "Unexpected embedding dimension."
            )

    def encode(
        self,
        texts: list[str],
        kind: str
    ) -> np.ndarray:

        if kind not in {"query", "passage"}:

            raise ValueError(
                "kind must be query or passage."
            )

        if not texts:

            raise ValueError("No texts to encode.")

        if any(not text.strip() for text in texts):

            raise ValueError("Empty embedding input.")

        self.load()

        import torch

        import torch.nn.functional as F

        prefixed = [
            f"{kind}: {text}"
            for text in texts
        ]

        vectors = []

        with torch.inference_mode():

            for start in range(
                0,
                len(prefixed),
                self.batch_size
            ):

                batch = prefixed[
                    start:start + self.batch_size
                ]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(self.device)
                    for key, value in inputs.items()
                }

                outputs = self.model(**inputs)

                hidden = outputs.last_hidden_state

                mask = inputs[
                    "attention_mask"
                ].unsqueeze(-1)

                mask = mask.to(hidden.dtype)

                # Mean pooling
                summed = (hidden * mask).sum(dim=1)

                count = mask.sum(dim=1).clamp(min=1e-9)

                embeddings = summed / count

                # L2 normalization
                embeddings = F.normalize(
                    embeddings,
                    p=2,
                    dim=1
                )

                vectors.append(
                    embeddings.cpu().numpy()
                )

        return np.concatenate(
            vectors,
            axis=0
        ).astype(np.float32)

    def encode_documents(self, texts):

        return self.encode(
            texts,
            kind="passage"
        )

    def encode_query(self, query):

        return self.encode(
            [query],
            kind="query"
        )[0]
