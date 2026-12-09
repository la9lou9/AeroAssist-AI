"""Smoke tests for the FastAPI service.

These run without the raw V2 corpus, without model checkpoints and without an
OpenRouter key: the service must still boot and serve the simulated flight
database in that degraded mode.
"""

from fastapi.testclient import TestClient

from src.v2 import api


def test_health_and_flights():
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["simulated"] is True
        assert payload["flights"] >= 1

        flights = client.get("/flights", params={"limit": 3})
        assert flights.status_code == 200
        rows = flights.json()
        assert 1 <= len(rows) <= 3
        assert all(row["is_simulated"] for row in rows)


def test_unknown_status_is_rejected():
    with TestClient(api.app) as client:
        response = client.get("/flights", params={"status": "teleporting"})
    assert response.status_code == 400


def test_rag_uses_bundled_approved_document():
    documents = api.BM25.search("poids des bagages en soute", top_k=2)
    assert documents
    assert documents[0]["document_id"]
