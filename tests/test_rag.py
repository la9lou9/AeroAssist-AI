
"""Lightweight RAG unit tests without model downloads."""

import re

import numpy as np

from src.rag.schemas import Document

from src.rag.chunker import DocumentChunker

from src.rag.vector_store import VectorStore


class FakeTokenizer:

    def __call__(self, text, **kwargs):

        return {
            "offset_mapping": [
                (match.start(), match.end())
                for match in re.finditer(r"\S+", text)
            ]
        }


def make_document():

    return Document(
        id="test-doc",
        title="Test document",
        text=(
            "one two three four five "
            "six seven eight nine ten"
        ),
        source_url="https://example.org/test",
        publisher="Test publisher",
        scope="general",
        retrieved_at="2026-01-01T00:00:00+00:00"
    )


def make_chunks():

    chunker = DocumentChunker(
        tokenizer=FakeTokenizer(),
        chunk_size=4,
        overlap=1
    )

    return chunker.split_document(
        make_document()
    )


def make_store():

    chunks = make_chunks()

    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    store = VectorStore()

    store.build(
        chunks,
        vectors
    )

    return store


def test_chunk_count():

    chunks = make_chunks()

    assert len(chunks) == 3


def test_chunk_overlap():

    chunks = make_chunks()

    assert chunks[0].text == (
        "one two three four"
    )

    assert chunks[1].text == (
        "four five six seven"
    )

    assert chunks[2].text == (
        "seven eight nine ten"
    )


def test_metadata_preserved():

    chunks = make_chunks()

    assert chunks[0].document_id == "test-doc"

    assert chunks[0].publisher == "Test publisher"

    assert chunks[0].scope == "general"


def test_character_offsets():

    document = make_document()

    for chunk in make_chunks():

        assert document.text[
            chunk.start:chunk.end
        ] == chunk.text


def test_similarity_search():

    store = make_store()

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1
    )

    assert len(results) == 1

    assert results[0].chunk_id == (
        "test-doc-0001"
    )

    assert np.isclose(
        results[0].score,
        1.0
    )


def test_index_persistence(tmp_path):

    store = make_store()

    path = tmp_path / "test_index.npz"

    store.save(path)

    restored = VectorStore()

    restored.load(path)

    assert len(restored.chunks) == 3

    assert np.allclose(
        restored.vectors,
        store.vectors
    )


def test_scope_filter():

    store = make_store()

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        scopes=["airline:TU"]
    )

    assert results == []
