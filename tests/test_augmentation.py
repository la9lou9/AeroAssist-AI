
"""Unit tests for the RAG augmentation module."""

import json

import pytest

from src.rag.augmentation import PromptBuilder
from src.rag.schemas import RetrievalResult


def create_result():

    return RetrievalResult(
        chunk_id="test-0001",
        document_id="test-document",
        title="Test baggage policy",
        text=(
            "Baggage allowance depends on "
            "the destination and travel cabin."
        ),
        source_url="https://example.org/baggage",
        publisher="Test airline",
        scope="airline:TEST",
        retrieved_at="2026-12-07T00:00:00Z",
        score=0.85
    )


def test_context_generation():

    builder = PromptBuilder()

    context = builder.build_context(
        [create_result()]
    )

    documents = json.loads(context)

    assert len(documents) == 1

    assert documents[0]["source_id"] == "S1"

    assert documents[0]["publisher"] == (
        "Test airline"
    )


def test_message_structure():

    builder = PromptBuilder()

    messages = builder.build(
        question="قداش نجم نهز معايا من كيلو؟",
        results=[create_result()]
    )

    assert len(messages) == 2

    assert messages[0]["role"] == "system"

    assert messages[1]["role"] == "user"


def test_derja_instruction():

    builder = PromptBuilder()

    messages = builder.build(
        question="Test question",
        results=[create_result()]
    )

    assert "Tunisian Derja" in (
        messages[0]["content"]
    )


def test_question_preserved():

    builder = PromptBuilder()

    question = "ضيعت الفاليزة متاعي"

    messages = builder.build(
        question=question,
        results=[create_result()]
    )

    assert question in messages[1]["content"]


def test_retrieved_content_preserved():

    builder = PromptBuilder()

    result = create_result()

    messages = builder.build(
        question="Baggage allowance?",
        results=[result]
    )

    assert result.text in messages[1]["content"]

    assert result.source_url in (
        messages[1]["content"]
    )


def test_empty_documents():

    builder = PromptBuilder()

    messages = builder.build(
        question="Test question",
        results=[]
    )

    assert "[]" in messages[1]["content"]

    assert "do not invent" in (
        messages[1]["content"]
    )


def test_empty_question():

    builder = PromptBuilder()

    with pytest.raises(ValueError):

        builder.build(
            question="",
            results=[]
        )
