
"""End-to-end RAG pipeline test without network or ML models."""

import re
import json

import numpy as np
import pytest

from src.rag import ingest, approve
from src.rag import engine as rag_module


class FakeTokenizer:

    def __call__(self, text, **kwargs):

        return {
            "offset_mapping": [
                (match.start(), match.end())
                for match in re.finditer(r"\S+", text)
            ]
        }


class FakeEmbeddingModel:

    def __init__(self):

        self.tokenizer = FakeTokenizer()

    def load(self):

        pass

    def encode_documents(self, texts):

        return np.array([
            self.encode_query(text)
            for text in texts
        ], dtype=np.float32)

    def encode_query(self, text):

        text = text.lower()

        if "luggage" in text or "baggage" in text:

            return np.array(
                [1.0, 0.0],
                dtype=np.float32
            )

        return np.array(
            [0.0, 1.0],
            dtype=np.float32
        )


def test_complete_offline_pipeline(
    tmp_path,
    monkeypatch
):

    # 1. Create isolated directories.

    raw = tmp_path / "raw"
    cleaned = tmp_path / "cleaned"
    approved = tmp_path / "approved"
    index = tmp_path / "index"

    for folder in [raw, cleaned, approved, index]:

        folder.mkdir()

    # 2. Define two synthetic documents.

    sources = [
        {
            "id": "demo_baggage",
            "title": "Baggage assistance",
            "publisher": "Test publisher",
            "scope": "general",
            "url": "https://example.org/baggage"
        },
        {
            "id": "demo_accessibility",
            "title": "Wheelchair assistance",
            "publisher": "Test publisher",
            "scope": "general",
            "url": "https://example.org/accessibility"
        }
    ]

    config = {
        "sources": sources,

        "embedding": {
            "model_id": "fake-model",
            "dimension": 2,
            "max_length": 512
        },

        "chunking": {
            "chunk_size": 220,
            "overlap": 40
        },

        "retrieval": {
            "top_k": 1
        }
    }

    # 3. Redirect modules to the temporary folders.

    monkeypatch.setattr(ingest, "RAW_DIR", raw)

    monkeypatch.setattr(
        ingest, "CLEANED_DIR", cleaned
    )

    monkeypatch.setattr(
        approve, "CLEANED_DIR", cleaned
    )

    monkeypatch.setattr(
        approve, "APPROVED_DIR", approved
    )

    monkeypatch.setattr(
        approve, "load_config", lambda: config
    )

    monkeypatch.setattr(
        rag_module, "APPROVED_DIR", approved
    )

    monkeypatch.setattr(
        rag_module, "INDEX_DIR", index
    )

    monkeypatch.setattr(
        rag_module, "load_config", lambda: config
    )

    monkeypatch.setattr(
        rag_module,
        "ensure_directories",
        lambda: None
    )

    # 4. Create local HTML documents.

    contents = [
        (
            "Passengers who cannot find their luggage "
            "should contact the baggage assistance service. "
            "They should provide their flight details, "
            "baggage tag and a description of the suitcase."
        ),
        (
            "Passengers requiring wheelchair assistance "
            "should contact the special assistance service. "
            "Staff members can provide mobility support "
            "throughout the passenger journey."
        )
    ]

    for source, content in zip(sources, contents):

        html = f"""
        <html>
            <body>
                <nav>Home | Contact</nav>
                <article>
                    <h1>{source["title"]}</h1>
                    <p>{content}</p>
                </article>
                <footer>Copyright</footer>
            </body>
        </html>
        """

        path = raw / f"{source['id']}.html"

        path.write_text(
            html,
            encoding="utf-8"
        )

    # 5. Ingestion: HTML -> JSON.

    for source in sources:

        ingest.process_source(
            source,
            config,
            local=True
        )

    assert len(list(cleaned.glob("*.json"))) == 2

    baggage = json.loads(
        (cleaned / "demo_baggage.json").read_text(
            encoding="utf-8"
        )
    )

    assert "luggage" in baggage["text"]

    # 6. Approve the synthetic documents.

    for source in sources:

        approve.approve_document(
            source["id"]
        )

    assert len(list(approved.glob("*.json"))) == 2

    # 7. Build the persistent index.

    rag = rag_module.RAGEngine(
        embedder=FakeEmbeddingModel()
    )

    rag.build_index()

    assert rag.index_path.exists()

    assert rag.store.vectors.shape == (2, 2)

    # 8. Reload the saved index.

    restored = rag_module.RAGEngine(
        embedder=FakeEmbeddingModel()
    )

    restored.load_index()

    # 9. Test retrieval.

    results = restored.retrieve(
        "Where is my luggage?",
        top_k=1
    )

    assert len(results) == 1

    assert results[0].document_id == "demo_baggage"

    assert np.isclose(
        results[0].score,
        1.0
    )

    assert results[0].source_url == (
        "https://example.org/baggage"
    )

    # 10. Verify stale index detection.

    (approved / "demo_baggage.json").unlink()

    with pytest.raises(
        RuntimeError,
        match="outdated"
    ):

        restored.load_index()
