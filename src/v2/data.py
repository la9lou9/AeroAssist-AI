"""Dataset locations and loaders for AeroAssist-TN V2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]

RAW_V2 = ROOT / "data" / "raw" / "v2"
PROCESSED_V2 = ROOT / "data" / "processed" / "v2"
REPORTS_V2 = ROOT / "reports" / "v2"
MODELS_V2 = ROOT / "models" / "v2"

SPLITS = ("train", "validation", "test")

TASKS = ("topic", "intent", "sentiment", "emotion")

ENTITY_LABELS = (
    "AGE",
    "AIRLINE",
    "AIRPORT",
    "BATTERY_CAPACITY",
    "BOOKING_REFERENCE",
    "DATE",
    "DESTINATION",
    "FLIGHT_NUMBER",
    "GATE",
    "PRICE",
    "QUANTITY",
    "TERMINAL",
    "TIME",
    "VOLUME",
    "WEIGHT",
)


def read_jsonl(path: Path) -> list[dict]:
    """Read a UTF-8 JSONL file, ignoring empty lines."""

    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Write rows to a UTF-8 JSONL file and return the row count."""

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _json_default(value: object):
    """Convert numpy scalars/arrays and paths so reports stay serialisable."""

    if isinstance(value, Path):
        return str(value)
    for method in ("item", "tolist"):
        accessor = getattr(value, method, None)
        if callable(accessor):
            return accessor()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def load_split(split: str, raw_dir: Path = RAW_V2) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return read_jsonl(raw_dir / f"{split}.jsonl")


def load_all(raw_dir: Path = RAW_V2) -> dict[str, list[dict]]:
    return {split: load_split(split, raw_dir) for split in SPLITS}


def load_knowledge(raw_dir: Path = RAW_V2) -> dict[str, dict]:
    rows = read_jsonl(raw_dir / "knowledge_base.jsonl")
    return {row["document_id"]: row for row in rows}


def load_provenance(raw_dir: Path = RAW_V2) -> dict[str, dict]:
    rows = read_jsonl(raw_dir / "provenance.jsonl")
    return {row["id"]: row for row in rows}


def load_ontology(raw_dir: Path = RAW_V2) -> dict:
    return json.loads((raw_dir / "ontology.json").read_text(encoding="utf-8"))


def subset_dir(split: str, processed_dir: Path = PROCESSED_V2) -> Path:
    return processed_dir / split
