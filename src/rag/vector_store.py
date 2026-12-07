
"""Persistent vector store using NumPy."""

import json

from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.rag.schemas import (
    Chunk,
    RetrievalResult
)


class VectorStore:

    def __init__(self):

        self.chunks: list[Chunk] = []

        self.vectors = None

        self.metadata = {}

    def build(self, chunks, vectors, metadata=None):

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional matrix."
            )

        if len(chunks) != len(vectors):

            raise ValueError(
                "Chunks and vectors count mismatch."
            )

        if not chunks:

            raise ValueError("Empty vector store.")

        if len({chunk.id for chunk in chunks}) != len(chunks):

            raise ValueError("Duplicate chunk IDs.")

        if not np.isfinite(vectors).all():

            raise ValueError("Invalid vector values.")

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        if np.any(norms < 1e-12):

            raise ValueError("Zero-length embedding.")

        self.chunks = list(chunks)

        self.vectors = vectors / norms

        self.metadata = metadata or {}

    def save(self, path: Path):

        if self.vectors is None:

            raise RuntimeError(
                "Build the vector store first."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        payload = {
            "chunks": [
                asdict(chunk)
                for chunk in self.chunks
            ],
            "metadata": self.metadata
        }

        temporary = path.with_suffix(".tmp")

        with temporary.open("wb") as file:

            np.savez_compressed(
                file,
                vectors=self.vectors,
                payload=json.dumps(
                    payload,
                    ensure_ascii=False
                )
            )

        temporary.replace(path)

        print(f"Index saved: {path}")

    def load(self, path: Path):

        path = Path(path)

        if not path.exists():

            raise FileNotFoundError(
                "Vector index does not exist."
            )

        with np.load(
            path,
            allow_pickle=False
        ) as archive:

            vectors = archive["vectors"]

            payload = json.loads(
                archive["payload"].item()
            )

        chunks = [
            Chunk(**record)
            for record in payload["chunks"]
        ]

        self.build(
            chunks,
            vectors,
            payload["metadata"]
        )

    def search(
        self,
        query_vector,
        top_k=3,
        scopes=None
    ) -> list[RetrievalResult]:

        if self.vectors is None:

            raise RuntimeError(
                "Vector store is not initialized."
            )

        if top_k < 1:

            raise ValueError("top_k must be positive.")

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        if query_vector.shape != (
            self.vectors.shape[1],
        ):

            raise ValueError(
                "Query dimension mismatch."
            )

        if not np.isfinite(query_vector).all():

            raise ValueError("Invalid query vector.")

        norm = np.linalg.norm(query_vector)

        if norm < 1e-12:

            raise ValueError("Zero-length query vector.")

        query_vector = query_vector / norm

        scores = self.vectors @ query_vector

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        allowed = (
            set(scopes)
            if scopes is not None
            else None
        )

        for index in ranked_indices:

            chunk = self.chunks[int(index)]

            if (
                allowed is not None
                and chunk.scope not in allowed
            ):

                continue

            results.append(
                RetrievalResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    title=chunk.title,
                    text=chunk.text,
                    source_url=chunk.source_url,
                    publisher=chunk.publisher,
                    scope=chunk.scope,
                    retrieved_at=chunk.retrieved_at,
                    score=float(scores[index])
                )
            )

            if len(results) == top_k:

                break

        return results
