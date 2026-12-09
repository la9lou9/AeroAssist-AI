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


def test_chat_falls_back_without_llm_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with TestClient(api.app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "TU720 بابها وين؟", "session_id": "fallback-test"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["response"].strip()
    assert payload["is_simulated"] is True
    assert payload["disclaimer"]
    # The deterministic fallback resolved the flight number through SQLite.
    assert payload["plan"]["source"] == "api"
    assert payload["context"]["api_result"]["flight_number"] == "TU720"


def test_chat_asks_for_missing_flight_number(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with TestClient(api.app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "وقتاش تقلع الرحلة؟", "session_id": "missing-slot"},
        )
    assert response.status_code == 200
    assert "نومرو" in response.json()["response"]
    assert response.json()["plan"]["missing_slots"] == ["flight_number"]


def test_fallback_resumes_pending_action_on_bare_flight_number(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with TestClient(api.app) as client:
        first = client.post(
            "/api/chat",
            json={"message": "وقتاش تقلع الرحلة؟", "session_id": "resume-test"},
        ).json()
        second = client.post(
            "/api/chat",
            json={"message": "TU720", "session_id": "resume-test"},
        ).json()

    assert first["plan"]["missing_slots"] == ["flight_number"]
    assert second["plan"]["action"] == "get_departure_time"
    assert second["plan"]["missing_slots"] == []
    assert second["context"]["api_result"]["flight_number"] == "TU720"
    assert second["response"].strip()


