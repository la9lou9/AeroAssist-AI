"""Evaluate Whisper checkpoints on the same Tunisian speech test set.

The test set is SLURP-TN (Elyadata/SLURP-TN), a Tunisian Derja spoken-language
understanding corpus with 893 test utterances.  Only the test parquet is used;
audio is decoded locally, resampled to 16 kHz mono.

Usage::

    python -m src.v2.asr_eval --limit 200
    python -m src.v2.asr_eval --models openai/whisper-small
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.v2.data import REPORTS_V2, write_json
from src.v2.text import strip_diacritics

MODELS = {
    "whisper-small": "openai/whisper-small",
    "tunisian-derja": "TheBiggyBang/whisper-small-tunisian-derja",
    "tunisian-dialect": "TuniSpeech-AI/whisper-tunisian-dialect",
}

PARQUET = Path("data/raw/slurp_tn/data/test-00000-of-00001.parquet")


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = strip_diacritics(value)
    value = value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    value = re.sub(r"[^\w\s\u0600-\u06ff]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def load_audio(audio: dict, target_sr: int = 16000) -> np.ndarray:
    payload = audio["bytes"] if isinstance(audio, dict) and audio.get("bytes") else None
    if payload is None:
        payload = Path(audio["path"]).read_bytes()
    values, sample_rate = sf.read(io.BytesIO(payload), dtype="float32")
    if values.ndim > 1:
        values = values.mean(axis=1)
    if sample_rate != target_sr:
        values = resample_poly(values, target_sr, sample_rate).astype(np.float32)
    return values


def load_rows(limit: int | None) -> pd.DataFrame:
    if not PARQUET.exists():
        raise FileNotFoundError(
            f"{PARQUET} is missing. Download it with: "
            "huggingface-cli download Elyadata/SLURP-TN "
            "data/test-00000-of-00001.parquet --repo-type dataset "
            "--local-dir data/raw/slurp_tn"
        )
    frame = pd.read_parquet(PARQUET)
    if limit:
        frame = frame.head(limit)
    return frame


def evaluate_model(
    key: str,
    model_id: str,
    frame: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> dict:
    print(f"\n=== {key}: {model_id} ===", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    model.eval()
    if getattr(model.generation_config, "forced_decoder_ids", None) is None:
        try:
            model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
                language="ar", task="transcribe"
            )
        except Exception:
            pass

    references = []
    hypotheses = []
    latencies = []
    durations = []
    started = time.perf_counter()

    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        audios = [load_audio(row["audio"]) for _, row in batch.iterrows()]
        durations.extend(len(audio) / 16000 for audio in audios)
        features = processor.feature_extractor(
            audios,
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.to(device)
        batch_started = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                features,
                max_new_tokens=128,
                num_beams=1,
                do_sample=False,
            )
        elapsed = time.perf_counter() - batch_started
        latencies.extend([elapsed / len(audios)] * len(audios))
        decoded = processor.batch_decode(generated, skip_special_tokens=True)
        references.extend(normalize(text) for text in batch["tun_transcription"].tolist())
        hypotheses.extend(normalize(text) for text in decoded)
        if (start // batch_size + 1) % 10 == 0:
            print(f"  {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)

    filtered = [(ref, hyp) for ref, hyp in zip(references, hypotheses) if ref]
    references = [item[0] for item in filtered]
    hypotheses = [item[1] for item in filtered]
    wer = float(jiwer.wer(references, hypotheses))
    cer = float(jiwer.cer(references, hypotheses))
    total_audio = float(np.sum(durations))
    total_inference = float(np.sum(latencies))
    return {
        "key": key,
        "model_id": model_id,
        "samples": len(references),
        "wer": wer,
        "cer": cer,
        "mean_latency_ms": float(np.mean(latencies) * 1000),
        "median_latency_ms": float(np.median(latencies) * 1000),
        "p95_latency_ms": float(np.percentile(latencies, 95) * 1000),
        "rtf": total_inference / total_audio if total_audio else None,
        "total_seconds": time.perf_counter() - started,
        "examples": [
            {"reference": ref, "hypothesis": hyp, "wer": float(jiwer.wer(ref, hyp))}
            for ref, hyp in list(zip(references, hypotheses))[:30]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default=None, help="cuda / cpu; defaults to cuda when available")
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}", flush=True)
    frame = load_rows(args.limit)
    results = {}
    for key in args.models:
        try:
            results[key] = evaluate_model(key, MODELS[key], frame, args.batch_size, device)
            print(
                f"{key}: WER={results[key]['wer']:.4f} CER={results[key]['cer']:.4f} "
                f"RTF={results[key]['rtf']:.3f}",
                flush=True,
            )
        except Exception as error:
            results[key] = {"error": str(error), "model_id": MODELS[key]}
            print(f"{key}: ERROR {error}", flush=True)

    report = {
        "dataset": "Elyadata/SLURP-TN test",
        "dataset_license": "see dataset card; research use",
        "samples": len(frame),
        "device": str(device),
        "models": results,
        "normalization": (
            "NFKC, lowercase, Arabic diacritics removed, alef/ya/ta-marbuta unified, "
            "punctuation removed."
        ),
        "note": (
            "The same test split and normalisation are used for every checkpoint. "
            "Whisper checkpoints are third-party models; their licences differ."
        ),
    }
    write_json(args.reports / "asr_comparison.json", report)

    lines = [
        "# ASR — comparaison Whisper sur SLURP-TN",
        "",
        "| Modèle | WER | CER | Latence moyenne | RTF |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, result in results.items():
        if "error" in result:
            lines.append(f"| {key} | erreur | — | — | — |")
        else:
            lines.append(
                f"| {key} | {result['wer']:.4f} | {result['cer']:.4f} | "
                f"{result['mean_latency_ms']:.0f} ms | {result['rtf']:.3f} |"
            )
    lines += [
        "",
        "Même test, même normalisation, même matériel. Les modèles sont des candidats tiers.",
    ]
    (args.reports / "asr_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {args.reports / 'asr_comparison.json'}")


if __name__ == "__main__":
    main()
