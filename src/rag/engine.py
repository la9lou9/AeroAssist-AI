
"""Lightweight semantic retrieval engine."""

import os
from pathlib import Path
from dataclasses import dataclass

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_DIR = ROOT / "data" / "knowledge"

CACHE_DIR = ROOT / "models" / "hf-cache" / "hub"

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:

    id: str
    text: str
    source: str


@dataclass
class RetrievalResult:

    chunk_id: str
    text: str
    source: str
    score: float


class EmbeddingModel:

    def __init__(self, model_id=MODEL_ID):

        self.model_id = model_id

        # Limit CPU parallelism.
        torch.set_num_threads(2)

        print(f"Loading embedding model: {model_id}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=str(CACHE_DIR),
            use_fast=True
        )

        self.model = AutoModel.from_pretrained(
            model_id,
            cache_dir=str(CACHE_DIR)
        )

        self.model.eval()

    def encode(self, texts):

        if not texts:
            raise ValueError("No texts to encode.")

        vectors = []

        # Small batches to limit memory usage.
        batch_size = 4

        with torch.inference_mode():

            for start in range(0, len(texts), batch_size):

                batch = texts[start:start + batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt"
                )

                outputs = self.model(**inputs)

                token_embeddings = outputs.last_hidden_state

                mask = inputs["attention_mask"]

                mask = mask.unsqueeze(-1).expand(
                    token_embeddings.size()
                )

                mask = mask.to(token_embeddings.dtype)

                # Mean pooling.
                summed = (
                    token_embeddings * mask
                ).sum(dim=1)

                counts = mask.sum(dim=1).clamp(min=1e-9)

                embeddings = summed / counts

                # L2 normalization.
                embeddings = F.normalize(
                    embeddings,
                    p=2,
                    dim=1
                )

                vectors.append(
                    embeddings.cpu().numpy()
                )

        return np.concatenate(vectors, axis=0)


class RAGEngine:

    def __init__(self):

        self.embedder = EmbeddingModel()

        self.chunks = []

        self.vectors = None

    def load_documents(self, directory=KNOWLEDGE_DIR):

        documents = []

        for path in sorted(directory.glob("*.txt")):

            text = path.read_text(
                encoding="utf-8-sig"
            ).strip()

            if text:

                documents.append({
                    "source": path.name,
                    "text": text
                })

        if not documents:

            raise ValueError(
                "No knowledge documents found."
            )

        return documents

    def split_documents(
        self,
        documents,
        chunk_size=180,
        overlap=30
    ):

        if not 0 <= overlap < chunk_size <= 254:

            raise ValueError("Invalid chunk configuration.")

        chunks = []

        tokenizer = self.embedder.tokenizer

        for document in documents:

            paragraphs = document["text"].split("\n\n")

            for paragraph in paragraphs:

                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                tokens = tokenizer(
                    paragraph,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    truncation=False
                )

                offsets = tokens["offset_mapping"]

                for start in range(
                    0,
                    len(offsets),
                    chunk_size - overlap
                ):

                    end = min(
                        start + chunk_size,
                        len(offsets)
                    )

                    char_start = offsets[start][0]

                    char_end = offsets[end - 1][1]

                    chunk_text = paragraph[
                        char_start:char_end
                    ]

                    chunks.append(
                        Chunk(
                            id=f"chunk-{len(chunks) + 1:04d}",
                            text=chunk_text,
                            source=document["source"]
                        )
                    )

                    if end == len(offsets):
                        break

        return chunks

    def build_index(self):

        documents = self.load_documents()

        self.chunks = self.split_documents(
            documents
        )

        if not self.chunks:

            raise ValueError("No chunks generated.")

        self.vectors = self.embedder.encode([
            chunk.text
            for chunk in self.chunks
        ])

        print(f"Documents: {len(documents)}")

        print(f"Chunks: {len(self.chunks)}")

        print(
            f"Vector index shape: {self.vectors.shape}"
        )

    def retrieve(self, query, top_k=3):

        if self.vectors is None:

            raise RuntimeError(
                "Build the index before retrieval."
            )

        if not query.strip():

            raise ValueError("Query cannot be empty.")

        if top_k < 1:

            raise ValueError("top_k must be positive.")

        query_vector = self.embedder.encode(
            [query]
        )[0]

        # Normalized vectors:
        # dot product = cosine similarity.
        scores = self.vectors @ query_vector

        ranked_indices = np.argsort(
            -scores
        )[:top_k]

        results = []

        for index in ranked_indices:

            chunk = self.chunks[int(index)]

            results.append(
                RetrievalResult(
                    chunk_id=chunk.id,
                    text=chunk.text,
                    source=chunk.source,
                    score=float(scores[index])
                )
            )

        return results
