"""FastAPI + SQLite service for simulated flight data and the chat pipeline.

Run::

    uvicorn src.v2.api:app --reload
    # http://127.0.0.1:8000/          -> minimal chat UI
    # http://127.0.0.1:8000/docs      -> OpenAPI

All flight rows are simulated and flagged ``is_simulated=true``.  The service
must not be presented as an official airline or airport information system.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.v2.data import (
    MODELS_V2,
    PROCESSED_V2,
    RAW_V2,
    SPLITS,
    load_knowledge,
    load_split,
)
from src.v2.dialogue import API_ACTIONS, RuleDialogueManager
from src.v2.nlg import generate_darija_response, run_darija_agent
from src.v2.preprocess import Preprocessor
from src.v2.text import normalize_for_model, tokenize_with_offsets

LOGGER = logging.getLogger(__name__)
DB_PATH = PROCESSED_V2 / "airport.sqlite3"

STATUS_VALUES = ("scheduled", "delayed", "cancelled", "landed", "boarding", "departed")

EXTRA_FLIGHTS = [
    ("TU720", "Paris CDG", "T1", "A12"),
    ("AF1185", "Paris CDG", "T1", "B04"),
    ("QR640", "Toulouse", "T1", "B8"),
    ("TO630", "Lyon", "T1", "B6"),
    ("AT529", "Casablanca", "T2", "C3"),
    ("AT826", "Casablanca", "T2", "C7"),
    ("AF433", "Paris Orly", "T1", "A2"),
    ("LH1323", "Frankfurt", "T1", "D1"),
    ("TU721", "Nice", "T1", "A14"),
    ("TU722", "Marseille", "T1", "A15"),
    ("TU723", "Rome", "T1", "A16"),
    ("EK747", "Dubai", "T2", "E2"),
    ("MS843", "Le Caire", "T2", "F1"),
    ("TK661", "Istanbul", "T2", "G4"),
    ("SV365", "Djeddah", "T2", "H2"),
    ("IB332", "Madrid", "T1", "C1"),
    ("AZ864", "Milan", "T1", "C5"),
    ("TU724", "Alger", "T1", "A18"),
    ("TU725", "Tripoli", "T1", "A19"),
    ("AF434", "Paris Orly", "T1", "A3"),
    ("QR641", "Doha", "T1", "B9"),
    ("TO631", "Lyon", "T1", "B7"),
    ("AT530", "Casablanca", "T2", "C4"),
    ("AT827", "Casablanca", "T2", "C8"),
    ("LH1324", "Frankfurt", "T1", "D2"),
    ("EK748", "Dubai", "T2", "E3"),
    ("MS844", "Le Caire", "T2", "F2"),
    ("TK662", "Istanbul", "T2", "G5"),
    ("SV366", "Djeddah", "T2", "H3"),
    ("IB333", "Madrid", "T1", "C2"),
    ("AZ865", "Milan", "T1", "C6"),
]


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(force: bool = False) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if force and DB_PATH.exists():
        DB_PATH.unlink()
    connection = connect()
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS flights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            flight_number TEXT NOT NULL,
            destination TEXT,
            service_date TEXT NOT NULL,
            status TEXT NOT NULL,
            delay_minutes INTEGER NOT NULL DEFAULT 0,
            scheduled_departure TEXT,
            estimated_departure TEXT,
            estimated_arrival TEXT,
            gate TEXT,
            terminal TEXT,
            boarding_time TEXT,
            is_simulated INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL DEFAULT 'synthetic_v2',
            UNIQUE(flight_number, service_date)
        )
        """
    )
    connection.commit()
    if connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0] > 0 and not force:
        connection.close()
        return

    rows: dict[tuple[str, str], dict] = {}
    for split in SPLITS:
        for record in load_split(split, RAW_V2):
            result = record.get("api_result")
            if not result:
                continue
            key = (result["flight_number"], result["service_date"])
            rows[key] = result

    random.seed(42)
    for index, (flight_number, destination, terminal, gate) in enumerate(EXTRA_FLIGHTS):
        service_date = "2027-06-15"
        hour = 6 + (index * 37) % 16
        minute = (index * 13) % 60
        status = "delayed" if index % 7 == 0 else ("cancelled" if index % 17 == 0 else "scheduled")
        delay = 35 if status == "delayed" else 0
        total = hour * 60 + minute
        estimated = (total + delay) % 1440
        boarding = (total - 35) % 1440
        rows[(flight_number, service_date)] = {
            "is_simulated": True,
            "flight_number": flight_number,
            "destination": destination,
            "service_date": service_date,
            "status": status,
            "delay_minutes": delay,
            "scheduled_departure": f"{total // 60:02}:{total % 60:02}",
            "estimated_departure": f"{estimated // 60:02}:{estimated % 60:02}",
            "estimated_arrival": f"{(estimated + 150) % 1440 // 60:02}:{(estimated + 150) % 60:02}",
            "gate": gate,
            "terminal": terminal,
            "boarding_time": f"{boarding // 60:02}:{boarding % 60:02}",
        }

    for result in rows.values():
        connection.execute(
            """
            INSERT OR REPLACE INTO flights (
                flight_number, destination, service_date, status, delay_minutes,
                scheduled_departure, estimated_departure, estimated_arrival,
                gate, terminal, boarding_time, is_simulated, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'synthetic_v2')
            """,
            (
                result["flight_number"],
                result.get("destination"),
                result["service_date"],
                result["status"],
                result.get("delay_minutes", 0),
                result.get("scheduled_departure"),
                result.get("estimated_departure"),
                result.get("estimated_arrival"),
                result.get("gate"),
                result.get("terminal"),
                result.get("boarding_time"),
            ),
        )
    connection.commit()
    print(f"Seeded {len(rows)} simulated flights into {DB_PATH}")
    connection.close()


def row_to_dict(row: sqlite3.Row) -> dict:
    payload = dict(row)
    payload["is_simulated"] = bool(payload["is_simulated"])
    return payload


def get_flight(flight_number: str, service_date: str | None = None) -> dict | None:
    connection = connect()
    query = "SELECT * FROM flights WHERE UPPER(flight_number) = UPPER(?)"
    params: list[Any] = [flight_number]
    if service_date:
        query += " AND service_date = ?"
        params.append(service_date)
    query += " ORDER BY service_date DESC LIMIT 1"
    row = connection.execute(query, params).fetchone()
    connection.close()
    return row_to_dict(row) if row else None


def list_flights(status: str | None = None, limit: int = 50) -> list[dict]:
    connection = connect()
    query = "SELECT * FROM flights"
    params: list[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY service_date, scheduled_departure LIMIT ?"
    params.append(limit)
    rows = connection.execute(query, params).fetchall()
    connection.close()
    return [row_to_dict(row) for row in rows]


def search_flights(
    flight_number: str | None = None,
    destination: str | None = None,
    status: str | None = None,
    limit: int = 5,
) -> list[dict]:
    if flight_number:
        row = get_flight(flight_number.replace(" ", ""))
        return [row] if row else []
    connection = connect()
    query = "SELECT * FROM flights WHERE 1=1"
    params: list[Any] = []
    if destination:
        query += " AND LOWER(destination) LIKE ?"
        params.append(f"%{destination.strip().lower()}%")
    if status:
        query += " AND status = ?"
        params.append(status.strip().lower())
    query += " ORDER BY service_date DESC, scheduled_departure LIMIT ?"
    params.append(limit)
    rows = connection.execute(query, params).fetchall()
    connection.close()
    return [row_to_dict(row) for row in rows]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = "default"
    include_context: bool = True


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class ChatResponse(BaseModel):
    session_id: str
    response: str
    nlu: dict
    plan: dict
    context: dict | None = None
    latency_ms: float
    is_simulated: bool = True
    disclaimer: str


class SessionStore:
    def __init__(self) -> None:
        self.sessions: dict[str, RuleDialogueManager] = {}
        self.histories: dict[str, list[dict[str, str]]] = {}

    def get(self, session_id: str) -> RuleDialogueManager:
        if session_id not in self.sessions:
            self.sessions[session_id] = RuleDialogueManager()
        return self.sessions[session_id]

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        return self.histories.setdefault(session_id, [])


SESSIONS = SessionStore()


class HybridKnowledge:
    """Hybrid RAG combining BM25 lexical search and E5 dense vectors via RRF."""

    def __init__(self) -> None:
        self.documents: list[dict] = list(load_knowledge(RAW_V2).values())
        approved_dir = Path(__file__).resolve().parents[2] / "data" / "knowledge" / "approved"
        for path in approved_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.documents.append(
                {
                    "document_id": payload.get("id", path.stem),
                    "title": payload.get("title", path.stem),
                    "text": payload.get("text", ""),
                    "source_type": "official_approved",
                    "publisher": payload.get("publisher"),
                    "source_url": payload.get("source_url"),
                }
            )
        self.ids = [document["document_id"] for document in self.documents]
        self.by_id = {document["document_id"]: document for document in self.documents}
        self.tokenized = [self._tokens(document["text"]) for document in self.documents]
        self.bm25 = BM25Okapi(self.tokenized)

        self._encoder = None
        self._embeddings: np.ndarray | None = None
        self._e5_failed = False

    @staticmethod
    def _tokens(text: str) -> list[str]:
        normalized = normalize_for_model(text)
        return [
            str(token["text"]).casefold()
            for token in tokenize_with_offsets(normalized)
            if any(char.isalnum() for char in str(token["text"]))
        ]

    def _ensure_e5(self) -> bool:
        if self._embeddings is not None and self._encoder is not None:
            return True
        if self._e5_failed:
            return False
        try:
            from src.v2.rag import E5Encoder

            cache_dir = MODELS_V2 / "rag"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / "e5_api_documents.npz"

            self._encoder = E5Encoder()
            if cache_path.exists():
                payload = np.load(cache_path, allow_pickle=True)
                if list(payload["ids"]) == self.ids:
                    self._embeddings = payload["embeddings"]
                    return True

            texts = [document["text"] for document in self.documents]
            self._embeddings = self._encoder.encode(texts, prefix="passage")
            np.savez_compressed(
                cache_path,
                ids=np.array(self.ids),
                embeddings=self._embeddings,
            )
            return True
        except Exception as error:
            self._e5_failed = True
            LOGGER.warning("Hybrid RAG falling back to BM25 only: %s", error)
            return False

    def search(self, query: str, top_k: int = 2, depth: int = 30) -> list[dict]:
        bm25_scores = self.bm25.get_scores(self._tokens(query))
        bm25_order = np.argsort(bm25_scores)[::-1][:depth]

        if not self._ensure_e5():
            return [
                {**self.documents[int(index)], "score": float(bm25_scores[int(index)])}
                for index in bm25_order[:top_k]
            ]

        query_vec = self._encoder.encode([query], prefix="query")[0]
        vec_scores = self._embeddings @ query_vec
        vec_order = np.argsort(vec_scores)[::-1][:depth]

        fused: dict[str, float] = {}
        for rank, index in enumerate(bm25_order):
            doc_id = self.ids[int(index)]
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
        for rank, index in enumerate(vec_order):
            doc_id = self.ids[int(index)]
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)

        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [{**self.by_id[doc_id], "score": float(score)} for doc_id, score in ranked]


BM25Knowledge = HybridKnowledge


class NLUPipeline:
    """MARBERTv2 multitask + CRF NER with classical TF-IDF & regex fallback."""

    def __init__(self) -> None:
        self.artifacts: dict[str, dict] = {}
        for task in ("intent", "topic", "sentiment", "emotion"):
            path = MODELS_V2 / "classical" / f"{task}.joblib"
            if not path.exists():
                continue
            import joblib

            self.artifacts[task] = joblib.load(path)

        self._marbert = None
        self._marbert_failed = False
        self._crf_tagger = None
        self._crf_checked = False

    def _ensure_marbert(self) -> bool:
        if self._marbert is not None:
            return True
        if self._marbert_failed:
            return False
        ckpt_path = MODELS_V2 / "transformer" / "UBC-NLP__MARBERTv2_multitask.pt"
        if not ckpt_path.exists():
            self._marbert_failed = True
            return False
        try:
            import torch
            from transformers import AutoTokenizer
            from src.v2.train_transformer import MultiTaskClassifier

            payload = torch.load(ckpt_path, map_location="cpu")
            model_name = payload["model_name"]
            labels = payload["labels"]
            max_len = int(payload.get("max_len", 96))
            preprocessing = payload.get("preprocessing", "norm")

            num_labels = {task: len(task_labels) for task, task_labels in labels.items()}
            model = MultiTaskClassifier(model_name, num_labels)
            model.load_state_dict(payload["state_dict"])
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                model = model.half()
            model = model.to(device)
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._marbert = {
                "model": model,
                "tokenizer": tokenizer,
                "labels": labels,
                "max_len": max_len,
                "preprocessing": preprocessing,
                "device": device,
            }
            return True
        except Exception as error:
            self._marbert_failed = True
            LOGGER.warning("MARBERTv2 NLU fallback to classical: %s", error)
            return False

    def _ensure_crf(self):
        if self._crf_checked:
            return self._crf_tagger
        self._crf_checked = True
        crf_path = MODELS_V2 / "ner" / "crf.crfsuite"
        if crf_path.exists():
            try:
                import pycrfsuite

                tagger = pycrfsuite.Tagger()
                tagger.open(str(crf_path))
                self._crf_tagger = tagger
            except Exception as error:
                LOGGER.warning("CRF NER unavailable: %s", error)
        return self._crf_tagger

    def predict(self, text: str) -> tuple[dict, list[dict]]:
        predictions = {}
        if self._ensure_marbert():
            import torch

            bundle = self._marbert
            value = Preprocessor(bundle["preprocessing"])(text)
            enc = bundle["tokenizer"](
                value,
                truncation=True,
                max_length=bundle["max_len"],
                return_tensors="pt",
            ).to(bundle["device"])
            with torch.no_grad():
                outputs = bundle["model"].encoder(**enc)
                pooled = outputs.last_hidden_state[:, 0]
                for task, head in bundle["model"].heads.items():
                    logits = head(pooled.float() if head.weight.dtype == torch.float32 else pooled)
                    probs = torch.softmax(logits.float(), dim=-1)[0]
                    idx = int(torch.argmax(probs).item())
                    predictions[task] = {
                        "label": bundle["labels"][task][idx],
                        "score": float(probs[idx].item()),
                    }
        else:
            for task, artifact in self.artifacts.items():
                processor = Preprocessor(artifact.get("preprocessing", "norm"))
                value = processor(text)
                pipeline = artifact["pipeline"]
                label = str(pipeline.predict([value])[0])
                score = None
                if hasattr(pipeline, "predict_proba"):
                    probabilities = pipeline.predict_proba([value])[0]
                    score = float(max(probabilities))
                elif hasattr(pipeline, "decision_function"):
                    margin = float(max(pipeline.decision_function([value])[0]))
                    score = 1.0 / (1.0 + pow(2.718281828, -margin))
                predictions[task] = {"label": label, "score": score}

        if "intent" not in predictions:
            predictions["intent"] = {"label": self._fallback_intent(text), "score": None}
        if "topic" not in predictions:
            predictions["topic"] = {"label": "vol", "score": None}
        if "sentiment" not in predictions:
            predictions["sentiment"] = {"label": "neutre", "score": None}
        if "emotion" not in predictions:
            predictions["emotion"] = {"label": "neutre", "score": None}

        return predictions, self.predict_entities(text)

    def predict_entities(self, text: str) -> list[dict]:
        entities = extract_entities(text)
        seen = {(e["label"], e["text"].upper()) for e in entities}
        tagger = self._ensure_crf()
        if tagger is not None:
            from src.v2.e2e import bio_to_entities
            from src.v2.train_ner import word_features

            normalized = normalize_for_model(text)
            tokens = tokenize_with_offsets(normalized)
            if tokens:
                words = [str(token["text"]) for token in tokens]
                tags = tagger.tag([word_features(words, index) for index in range(len(words))])
                for entity in bio_to_entities(tokens, tags):
                    raw_index = text.find(entity["text"].replace(" ", ""))
                    if raw_index >= 0:
                        entity["start"] = raw_index
                        entity["end"] = raw_index + len(entity["text"].replace(" ", ""))
                    key = (entity["label"], entity["text"].upper())
                    if key not in seen:
                        seen.add(key)
                        entities.append(entity)
        return entities

    @staticmethod
    def _fallback_intent(text: str) -> str:
        value = text.casefold()
        rules = [
            (("باب", "gate", "porte"), "porte_embarquement"),
            (("ترمينال", "terminal"), "terminal_vol"),
            (("وقتاش", "وقت الإقلاع", "départ", "depart"), "heure_depart"),
            (("فاليزة", "باجاج", "bagage", "soute"), "bagage_cabine"),
            (("تاكسي", "taxi"), "taxi"),
            (("ويفي", "wifi"), "wifi"),
            (("فول", "vol", "flight"), "statut_vol"),
        ]
        for keywords, intent in rules:
            if any(keyword in value for keyword in keywords):
                return intent
        return "statut_vol"


BM25 = BM25Knowledge()
NLU = NLUPipeline()


def extract_entities(text: str) -> list[dict]:
    entities = []
    for match in re.finditer(r"\b[A-Z]{2}\s?\d{2,4}\b", text):
        entities.append(
            {
                "text": match.group(0).replace(" ", ""),
                "label": "FLIGHT_NUMBER",
                "start": match.start(),
                "end": match.end(),
            }
        )
    for match in re.finditer(r"\b\d{1,2}:\d{2}\b", text):
        entities.append(
            {"text": match.group(0), "label": "TIME", "start": match.start(), "end": match.end()}
        )
    return entities


def chat(request: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    manager = SESSIONS.get(request.session_id)
    history = SESSIONS.get_history(request.session_id)
    nlu, entities = NLU.predict(request.message)
    plan = manager.handle(request.message, nlu["intent"]["label"], entities)

    api_result: dict | None = None
    documents: list[dict] = []
    action = plan.action
    source = plan.source

    try:
        agent_out = run_darija_agent(
            user_message=request.message,
            history=history,
            nlu=nlu,
            entities=entities,
            rag_tool=BM25.search,
            flights_tool=search_flights,
        )
        response = agent_out["response"]
        documents = agent_out["documents"]
        flights = agent_out["flights"]
        api_result = flights[0] if flights else None
        used = set(agent_out["tools_used"])
        if used == {"search_rag", "query_flights"}:
            source, action = "hybrid", "agent_rag+flights"
        elif "query_flights" in used:
            source, action = "api", "agent_flights"
        elif "search_rag" in used:
            source, action = "rag", "agent_rag"
        else:
            source, action = "direct", "agent_direct"
    except Exception as error:
        LOGGER.warning("Agent fallback to rule+template: %s", error)
        flight = manager.state.first("flight_number")
        api_result = get_flight(flight) if flight else None
        if plan.source in ("rag", "hybrid") or plan.action == "search_unknown":
            documents = BM25.search(request.message, top_k=2)
        response = generate_darija_response(
            user_message=request.message,
            action=plan.action,
            intent=plan.intent,
            api_result=api_result,
            documents=documents,
            missing_slots=plan.missing_slots,
            include_simulation_notice=bool(api_result),
            use_llm=False,
        )

    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": response})
    if len(history) > 16:
        del history[:-16]

    context = None
    if request.include_context:
        context = {
            "api_result": api_result,
            "documents": [
                {
                    "document_id": document["document_id"],
                    "title": document.get("title"),
                    "source_type": document.get("source_type", "synthetic"),
                    "text": document["text"][:400],
                }
                for document in documents
            ],
        }

    return ChatResponse(
        session_id=request.session_id,
        response=response,
        nlu=nlu,
        plan={
            "action": action,
            "intent": plan.intent,
            "source": source,
            "missing_slots": plan.missing_slots,
            "slots": plan.slots,
        },
        context=context,
        latency_ms=(time.perf_counter() - started) * 1000,
        disclaimer=(
            "Données de vol simulées, corpus synthétique. "
            "Ne pas utiliser comme information officielle."
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AeroAssist-TN V2",
    description="Simulated airport assistant in Tunisian Darija (text/voice demo).",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    connection = connect()
    count = connection.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
    connection.close()
    return {
        "status": "ok",
        "flights": count,
        "simulated": True,
        "nlu_tasks": sorted(NLU.artifacts),
        "knowledge_documents": len(BM25.documents),
    }


@app.get("/flights")
def flights(status: str | None = Query(default=None), limit: int = Query(default=50, le=200)) -> list[dict]:
    if status and status not in STATUS_VALUES:
        raise HTTPException(status_code=400, detail=f"Unknown status: {status}")
    return list_flights(status, limit)


@app.get("/flights/{flight_number}")
def flight(flight_number: str, date: str | None = None) -> dict:
    result = get_flight(flight_number, date)
    if not result:
        raise HTTPException(status_code=404, detail="Simulated flight not found")
    return result


@app.get("/flights/{flight_number}/status")
def flight_status(flight_number: str, date: str | None = None) -> dict:
    result = get_flight(flight_number, date)
    if not result:
        raise HTTPException(status_code=404, detail="Simulated flight not found")
    return {
        "flight_number": result["flight_number"],
        "status": result["status"],
        "delay_minutes": result["delay_minutes"],
        "estimated_departure": result["estimated_departure"],
        "is_simulated": True,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    return chat(request)


ASR_ENGINE = None
TTS_ENGINE = None


VOSK_MODEL_DIR = MODELS_V2 / "asr" / "linto-asr-ar-tn-0.1" / "vosk-model"
ASR_MODEL_ID = "TheBiggyBang/whisper-small-tunisian-derja"
ASR_FALLBACK_ID = "openai/whisper-small"


def get_asr():
    global ASR_ENGINE
    if ASR_ENGINE is None:
        import torch

        if torch.cuda.is_available():
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            device = "cuda"
            dtype = torch.float16
            for model_id in (ASR_MODEL_ID, ASR_FALLBACK_ID):
                try:
                    processor = WhisperProcessor.from_pretrained(model_id)
                    model = WhisperForConditionalGeneration.from_pretrained(
                        model_id, torch_dtype=dtype
                    ).to(device)
                    model.eval()
                    ASR_ENGINE = ("whisper", (processor, model), device, model_id)
                    return ASR_ENGINE
                except Exception as error:
                    LOGGER.warning("Failed to load %s (%s)", model_id, error)

        if VOSK_MODEL_DIR.exists():
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            model = Model(str(VOSK_MODEL_DIR))
            ASR_ENGINE = ("vosk", model, "cpu", "linagora/linto-asr-ar-tn-0.1")
            return ASR_ENGINE

        raise RuntimeError("No ASR backend available (CUDA Whisper failed and Vosk model not found)")
    return ASR_ENGINE


def _decode_audio_16k(payload: bytes) -> np.ndarray:
    """Decode WAV/FLAC/OGG via soundfile or WebM/Opus/MP3 via PyAV into 16 kHz mono float32."""

    import io

    try:
        import soundfile as sf

        values, sample_rate = sf.read(io.BytesIO(payload), dtype="float32")
        if values.ndim > 1:
            values = values.mean(axis=1)
        if sample_rate != 16000:
            from scipy.signal import resample_poly

            values = resample_poly(values, 16000, sample_rate).astype(np.float32)
        return values.astype(np.float32)
    except Exception:
        import av

        container = av.open(io.BytesIO(payload))
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty audio file")
    try:
        values = _decode_audio_16k(payload)
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format ({error})",
        ) from error
    if values.size == 0:
        raise HTTPException(status_code=400, detail="Silent or empty recording")
    peak = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(values**2)))
    if peak < 0.002 or rms < 0.0003:
        raise HTTPException(
            status_code=400,
            detail="لم يتم التقاط صوت من الميكروفون (التسجيل صامت). تأكد من الميكروفون وحاول مجدداً.",
        )
    if peak < 0.2:
        values = (values * (0.5 / peak)).astype(np.float32)

    backend, engine, device, model_id = get_asr()
    if backend == "vosk":
        from vosk import KaldiRecognizer

        pcm16 = (np.clip(values, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        rec = KaldiRecognizer(engine, 16000)
        rec.AcceptWaveform(pcm16)
        text = json.loads(rec.FinalResult()).get("text", "").strip()
    else:
        import torch

        processor, model = engine
        extracted = processor.feature_extractor(
            values,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        features = extracted.input_features.to(device=device, dtype=model.dtype)
        attention_mask = extracted.attention_mask.to(device=device)
        generate_kwargs = {
            "max_new_tokens": 128,
            "attention_mask": attention_mask,
            "no_repeat_ngram_size": 3,
        }
        if model_id == ASR_FALLBACK_ID:
            generate_kwargs["language"] = "ar"
            generate_kwargs["task"] = "transcribe"
        with torch.no_grad():
            generated = model.generate(features, **generate_kwargs)
        text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    duration = float(len(values)) / 16000
    return {
        "text": text,
        "model": model_id,
        "duration_seconds": round(duration, 2),
        "is_simulated": True,
    }


def _primary_tts_engine():
    """Primary TTS chosen by ``TTS_PROVIDER`` (fish | silma | edge), default fish."""

    global TTS_ENGINE
    if TTS_ENGINE is None:
        from src.v2.nlg import _load_dotenv
        from src.v2 import tts as tts_module

        _load_dotenv()
        provider = os.environ.get("TTS_PROVIDER", "fish").strip().lower()
        if provider == "silma":
            TTS_ENGINE = tts_module.SilmaTTSAdapter()
        elif provider == "edge":
            TTS_ENGINE = tts_module.EdgeTTSAdapter()
        else:
            TTS_ENGINE = tts_module.FishAudioAdapter()
    return TTS_ENGINE


def _purge_old_tts(out_dir: Path, max_age_seconds: float = 600.0) -> None:
    """Delete generated ``response_*`` audio older than ``max_age_seconds``."""

    cutoff = time.time() - max_age_seconds
    for path in out_dir.glob("response_*"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


@app.post("/api/tts")
async def synthesize(request: TTSRequest):
    from src.v2.tts import EdgeTTSAdapter

    out_dir = PROCESSED_V2 / "tts"
    _purge_old_tts(out_dir)
    token = uuid.uuid4().hex[:12]
    try:
        engine = _primary_tts_engine()
        out = out_dir / f"response_{token}{engine.file_extension}"
        result = await engine.async_synthesize(request.text, out)
        return FileResponse(
            out,
            media_type=engine.media_type,
            filename=out.name,
            headers={"X-TTS-Engine": result.model_id},
        )
    except Exception as error:
        LOGGER.warning("Primary TTS failed, fallback to Edge-TTS: %s", error)
        out = out_dir / f"response_{token}.mp3"
        try:
            result = await EdgeTTSAdapter().async_synthesize(request.text, out)
        except Exception as edge_error:
            raise HTTPException(status_code=503, detail=str(edge_error)) from edge_error
        return FileResponse(
            out,
            media_type="audio/mpeg",
            filename=out.name,
            headers={"X-TTS-Engine": result.model_id},
        )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
