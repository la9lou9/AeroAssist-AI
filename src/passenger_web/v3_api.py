"""Opt-in V3 entry point for the existing passenger UI. No frontend changes."""
import os
from pathlib import Path
from src.passenger_web import api as original
from src.transformer.inference_v3 import V3Generator, DEFAULT_MODEL_DIR

original.MODEL_DIR = Path(os.environ.get('AEROASSIST_V3_MODEL_DIR', str(DEFAULT_MODEL_DIR)))
original._pipeline = None

def get_pipeline():
    if original._pipeline is None:
        from src.rag.transformer_generation import TransformerRAG
        generator = V3Generator(original.MODEL_DIR, threads=4)
        generator.load()
        original._pipeline = TransformerRAG(generator=generator)
    return original._pipeline

original.get_pipeline = get_pipeline
app = original.app
