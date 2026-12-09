"""Retrieval comparison for AeroAssist-TN: BM25, E5, hybrid and reranking.

The V2 knowledge base contains 224 synthetic passages.  Retrieval labels are
the ``relevant_documents`` field of the corpus, which is useful for a controlled
comparison but is not an exhaustive human relevance judgement.

Usage::

    python -m src.v2.rag --split test
    python -m src.v2.rag --split test --limit 200     # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.v2.data import (
    MODELS_V2,
    PROCESSED_V2,
    RAW_V2,
    REPORTS_V2,
    load_knowledge,
    read_jsonl,
    write_json,
)
from src.v2.preprocess import Preprocessor
from src.v2.text import tokenize_with_offsets

E5_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def tokenize_for_bm25(text: str) -> list[str]:
    normalized = Preprocessor("norm")(text)
    return [
        str(token["text"]).casefold()
        for token in tokenize_with_offsets(normalized)
        if any(char.isalnum() for char in str(token["text"]))
    ]


class E5Encoder:
    def __init__(self, model_name: str = E5_MODEL, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: list[str], prefix: str, batch_size: int = 32) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [f"{prefix}: {text}" for text in texts[start : start + batch_size]]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            vectors.append(pooled.cpu().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 1), dtype=np.float32)


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def scores(self, query: str, passages: list[str], batch_size: int = 32) -> list[float]:
        values = []
        for start in range(0, len(passages), batch_size):
            batch = passages[start : start + batch_size]
            tokens = self.tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**tokens).logits.view(-1)
            values.extend(logits.cpu().tolist())
        return values


class KnowledgeIndex:
    def __init__(self, knowledge: dict[str, dict], cache_dir: Path, device: str | None = None):
        self.knowledge = knowledge
        self.documents = list(knowledge.values())
        self.ids = [document["document_id"] for document in self.documents]
        self.texts = [document["text"] for document in self.documents]
        self.tokenized = [tokenize_for_bm25(text) for text in self.texts]
        self.bm25 = BM25Okapi(self.tokenized)

        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_path = self.cache_dir / "e5_documents.npz"
        self.encoder = E5Encoder(device=device)
        if self.embedding_path.exists():
            payload = np.load(self.embedding_path, allow_pickle=True)
            if list(payload["ids"]) == self.ids:
                self.embeddings = payload["embeddings"]
            else:
                self.embeddings = self._build_embeddings()
        else:
            self.embeddings = self._build_embeddings()

    def _build_embeddings(self) -> np.ndarray:
        started = time.perf_counter()
        embeddings = self.encoder.encode(self.texts, prefix="passage")
        np.savez_compressed(self.embedding_path, ids=np.array(self.ids), embeddings=embeddings)
        print(f"Built E5 index for {len(self.ids)} passages in {time.perf_counter() - started:.1f}s")
        return embeddings

    def bm25_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize_for_bm25(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.ids[index], float(scores[index])) for index in order]

    def vector_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        vector = self.encoder.encode([query], prefix="query")[0]
        scores = self.embeddings @ vector
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.ids[index], float(scores[index])) for index in order]

    def hybrid_search(self, query: str, top_k: int, depth: int = 30) -> list[tuple[str, float]]:
        bm25 = self.bm25_search(query, depth)
        vector = self.vector_search(query, depth)
        fused: dict[str, float] = {}
        for rank, (document_id, _) in enumerate(bm25):
            fused[document_id] = fused.get(document_id, 0.0) + 1.0 / (60 + rank + 1)
        for rank, (document_id, _) in enumerate(vector):
            fused[document_id] = fused.get(document_id, 0.0) + 1.0 / (60 + rank + 1)
        return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def rerank(self, query: str, candidates: list[tuple[str, float]], top_k: int, reranker: Reranker):
        passages = [self.knowledge[document_id]["text"] for document_id, _ in candidates]
        scores = reranker.scores(query, passages)
        ranked = sorted(
            zip([document_id for document_id, _ in candidates], scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]


def metrics(ranked_ids: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked_ids[:k]
    hits = len(set(top) & relevant)
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, document_id in enumerate(top)
        if document_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    first = next(
        (rank + 1 for rank, document_id in enumerate(top) if document_id in relevant),
        None,
    )
    return {
        f"precision@{k}": hits / k,
        f"recall@{k}": hits / max(1, len(relevant)),
        f"mrr@{k}": 1.0 / first if first else 0.0,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        f"hit@{k}": 1.0 if hits else 0.0,
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else []
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def evaluate(index: KnowledgeIndex, queries: list[dict], methods: dict[str, object], reranker: Reranker, limit: int | None) -> dict:
    if limit:
        queries = queries[:limit]
    per_method: dict[str, list[dict]] = {name: [] for name in methods}
    started = time.perf_counter()
    examples = []
    for number, query in enumerate(queries, 1):
        relevant = set(query["positive_ids"])
        results = {}
        results["bm25"] = [document_id for document_id, _ in index.bm25_search(query["question"], 10)]
        results["vector"] = [document_id for document_id, _ in index.vector_search(query["question"], 10)]
        hybrid = index.hybrid_search(query["question"], 20)
        results["hybrid"] = [document_id for document_id, _ in hybrid[:10]]
        results["hybrid_rerank"] = [
            document_id
            for document_id, _ in index.rerank(query["question"], hybrid, 10, reranker)
        ]
        for method, ranked in results.items():
            for k in (1, 3, 5, 10):
                per_method[method].append(metrics(ranked, relevant, k))
        if len(examples) < 30:
            examples.append(
                {
                    "id": query["id"],
                    "question": query["question"],
                    "positive_ids": sorted(relevant),
                    "rankings": results,
                }
            )
        if number % 250 == 0:
            print(f"  {number}/{len(queries)} queries", flush=True)

    summary = {
        method: {
            "precision@1": mean_metrics(rows)["precision@1"],
            "precision@3": mean_metrics(rows)["precision@3"],
            "precision@5": mean_metrics(rows)["precision@5"],
            "recall@1": mean_metrics(rows)["recall@1"],
            "recall@3": mean_metrics(rows)["recall@3"],
            "recall@5": mean_metrics(rows)["recall@5"],
            "mrr@10": mean_metrics(rows)["mrr@10"],
            "ndcg@10": mean_metrics(rows)["ndcg@10"],
        }
        for method, rows in per_method.items()
    }
    return {
        "queries": len(queries),
        "seconds": time.perf_counter() - started,
        "methods": summary,
        "examples": examples,
        "note": (
            "Relevance labels are corpus annotations (2/4/7 relevant passages), not an "
            "exhaustive human judgement. Synthetic passages only."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--raw", type=Path, default=RAW_V2)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--models", type=Path, default=MODELS_V2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    knowledge = load_knowledge(args.raw)
    index = KnowledgeIndex(knowledge, args.models / "rag", device=args.device)
    queries = read_jsonl(args.processed / args.split / "retrieval.jsonl")
    reranker = Reranker(device=args.device)
    result = evaluate(
        index,
        queries,
        {"bm25": None, "vector": None, "hybrid": None, "hybrid_rerank": None},
        reranker,
        args.limit,
    )
    result["split"] = args.split
    result["knowledge_documents"] = len(knowledge)
    write_json(args.reports / "rag_retrieval.json", result)

    lines = [
        "# RAG — comparaison du rappel",
        "",
        f"Splits : {args.split}; {result['queries']} requêtes; {len(knowledge)} passages synthétiques.",
        "",
        "| Méthode | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, values in result["methods"].items():
        lines.append(
            f"| {method} | {values['precision@1']:.4f} | {values['precision@3']:.4f} | "
            f"{values['precision@5']:.4f} | {values['recall@1']:.4f} | "
            f"{values['recall@3']:.4f} | {values['recall@5']:.4f} | "
            f"{values['mrr@10']:.4f} | {values['ndcg@10']:.4f} |"
        )
    lines += [
        "",
        "Les labels de pertinence proviennent du corpus : ils sont partiels et synthétiques.",
    ]
    (args.reports / "rag_retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result["methods"], indent=2))
    print(f"Saved: {args.reports / 'rag_retrieval.json'}")


if __name__ == "__main__":
    main()
