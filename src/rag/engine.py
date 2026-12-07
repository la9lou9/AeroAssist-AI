
"""RAG orchestration engine."""

import json
import hashlib

from datetime import datetime, timezone

from src.rag.settings import (
    APPROVED_DIR,
    INDEX_DIR,
    load_config,
    ensure_directories
)

from src.rag.schemas import Document

from src.rag.chunker import DocumentChunker

from src.rag.embeddings import EmbeddingModel

from src.rag.vector_store import VectorStore


class RAGEngine:

    def __init__(self, embedder=None):

        self.config = load_config()

        self.embedder = (
            embedder
            if embedder is not None
            else EmbeddingModel(
                self.config["embedding"]
            )
        )

        self.store = VectorStore()

        self.index_path = (
            INDEX_DIR / "airport_index.npz"
        )

    def load_documents(self):

        documents = []

        for path in sorted(
            APPROVED_DIR.glob("*.json")
        ):

            data = json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

            document = Document(**data)

            if document.text.strip():

                documents.append(document)

        if not documents:

            raise ValueError(
                "No approved documents found. "
                "Complete ingestion and approval first."
            )

        return documents

    def corpus_fingerprint(self):

        digest = hashlib.sha256()

        for path in sorted(
            APPROVED_DIR.glob("*.json")
        ):

            digest.update(
                path.name.encode("utf-8")
            )

            digest.update(
                hashlib.sha256(
                    path.read_bytes()
                ).digest()
            )

        return digest.hexdigest()

    def index_signature(self):

        return {
            "corpus_sha256": self.corpus_fingerprint(),
            "model_id": self.config["embedding"]["model_id"],
            "dimension": self.config["embedding"]["dimension"],
            "max_length": self.config["embedding"]["max_length"],
            "chunking": self.config["chunking"],
            "embedding_strategy": "e5-mean-pooling-v1"
        }

    def build_index(self):

        ensure_directories()

        # Load approved documents first.
        # Do not load ML models if documents are missing.

        documents = self.load_documents()

        signature = self.index_signature()

        print(f"Approved documents: {len(documents)}")

        self.embedder.load()

        chunk_config = self.config["chunking"]

        if (
            chunk_config["chunk_size"] + 16
            > self.config["embedding"]["max_length"]
        ):

            raise ValueError(
                "Chunk size exceeds embedding token budget."
            )

        chunker = DocumentChunker(
            tokenizer=self.embedder.tokenizer,
            chunk_size=chunk_config["chunk_size"],
            overlap=chunk_config["overlap"]
        )

        chunks = chunker.split_documents(
            documents
        )

        if not chunks:

            raise ValueError("No chunks generated.")

        print(f"Chunks generated: {len(chunks)}")

        print("Generating document embeddings...")

        vectors = self.embedder.encode_documents(
            [
                chunk.text
                for chunk in chunks
            ]
        )

        if signature != self.index_signature():

            raise RuntimeError(
                "Documents changed during indexing."
            )

        metadata = {
            **signature,
            "documents": len(documents),
            "chunks": len(chunks),
            "created_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        self.store.build(
            chunks,
            vectors,
            metadata
        )

        self.store.save(
            self.index_path
        )

        print(f"Index shape: {vectors.shape}")

        print("Indexing completed.")

    def load_index(self):

        self.store.load(
            self.index_path
        )

        signature = self.index_signature()

        for key, expected in signature.items():

            if self.store.metadata.get(key) != expected:

                raise RuntimeError(
                    "Vector index is outdated. "
                    "Rebuild the index."
                )

        if (
            self.store.vectors.shape[1]
            != self.config["embedding"]["dimension"]
        ):

            raise RuntimeError(
                "Stored embedding dimension mismatch."
            )

        print(
            f"Loaded {len(self.store.chunks)} chunks."
        )

    def retrieve(
        self,
        query,
        top_k=None,
        scopes=None
    ):

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        if not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        if top_k is None:

            top_k = self.config[
                "retrieval"
            ]["top_k"]

        if top_k < 1:

            raise ValueError(
                "top_k must be positive."
            )

        if self.store.vectors is None:

            self.load_index()

        query_vector = self.embedder.encode_query(
            query
        )

        results = self.store.search(
            query_vector,
            top_k=top_k,
            scopes=scopes
        )

        return results
