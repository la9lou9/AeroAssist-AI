
"""Centralized RAG configuration."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "configs" / "rag.json"

KNOWLEDGE_DIR = ROOT / "data" / "knowledge"

RAW_DIR = KNOWLEDGE_DIR / "raw"

CLEANED_DIR = KNOWLEDGE_DIR / "cleaned"

APPROVED_DIR = KNOWLEDGE_DIR / "approved"

INDEX_DIR = KNOWLEDGE_DIR / "index"

CACHE_DIR = ROOT / "models" / "hf-cache" / "hub"


def load_config():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def ensure_directories():

    directories = [
        RAW_DIR,
        CLEANED_DIR,
        APPROVED_DIR,
        INDEX_DIR,
        CACHE_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )
