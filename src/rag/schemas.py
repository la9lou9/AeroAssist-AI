
"""Data contracts for the RAG pipeline."""

from dataclasses import dataclass


@dataclass
class Document:

    id: str
    title: str
    text: str
    source_url: str
    publisher: str
    scope: str
    retrieved_at: str


@dataclass
class Chunk:

    id: str
    document_id: str
    title: str
    text: str
    source_url: str
    publisher: str
    scope: str
    retrieved_at: str
    start: int
    end: int


@dataclass
class RetrievalResult:

    chunk_id: str
    document_id: str
    title: str
    text: str
    source_url: str
    publisher: str
    scope: str
    retrieved_at: str
    score: float
