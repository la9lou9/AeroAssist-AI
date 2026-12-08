"""TTS evaluation for the Tunisian Darija voice demo.

The adapter tries Coqui XTTS with a Tunisian fine-tune.  Coqui is an optional
dependency: when it is unavailable the script still writes a report explaining
the blocker instead of silently skipping the step.

Intelligibility is estimated with a round-trip proxy: TTS output is transcribed
by Whisper and compared with the input text (WER/CER).  This is **not** a MOS.

Usage::

    python -m src.v2.tts_eval --limit 20
    python -m src.v2.tts_eval --model lahouarsamir/xtts-tunisian-derja --limit 10
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.v2.data import PROCESSED_V2, REPORTS_V2, write_json


def load_sentences(limit: int, processed: Path) -> list[str]:
    from src.v2.data import read_jsonl

    rows = read_jsonl(processed / "test" / "nlg.jsonl")
    sentences = []
    seen = set()
    for row in rows:
        text = (row.get("response") or "").strip()
        if not text or text in seen:
            continue
        if len(text) > 220:
            continue
        seen.add(text)
        sentences.append(text)
        if len(sentences) >= limit:
            break
    return sentences


def roundtrip(sentences: list[str], audio_paths: list[Path]) -> dict:
    """Transcribe generated audio with Whisper and compare with the input."""

    import io

    import jiwer
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from src.v2.asr_eval import normalize

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device)
    model.eval()

    references = []
    hypotheses = []
    for text, path in zip(sentences, audio_paths):
        values, sample_rate = sf.read(io.BytesIO(path.read_bytes()), dtype="float32")
        if values.ndim > 1:
            values = values.mean(axis=1)
        if sample_rate != 16000:
            from scipy.signal import resample_poly

            values = resample_poly(values, 16000, sample_rate).astype(np.float32)
        features = processor.feature_extractor(
            values, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device)
        with torch.no_grad():
            generated = model.generate(features, max_new_tokens=128)
        hypothesis = processor.batch_decode(generated, skip_special_tokens=True)[0]
        references.append(normalize(text))
        hypotheses.append(normalize(hypothesis))

    return {
        "samples": len(references),
        "wer": float(jiwer.wer(references, hypotheses)),
        "cer": float(jiwer.cer(references, hypotheses)),
        "examples": [
            {"reference": reference, "transcript": hypothesis}
            for reference, hypothesis in list(zip(references, hypotheses))[:20]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="lahouarsamir/xtts-tunisian-derja")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--processed", type=Path, default=PROCESSED_V2)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--skip-roundtrip", action="store_true")
    args = parser.parse_args()

    sentences = load_sentences(args.limit, args.processed)
    output_dir = args.processed.parent / "audio" / "tts_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "model_id": args.model,
        "samples": len(sentences),
        "device": "cuda",
        "note": (
            "XTTS Tunisian fine-tune. Licence and speaker consent must be checked "
            "before any non-research use. Round-trip WER is not a MOS."
        ),
    }

    try:
        from src.v2.tts import XTTSAdapter

        adapter = XTTSAdapter(args.model)
        started = time.perf_counter()
        results = []
        for index, sentence in enumerate(sentences, 1):
            path = output_dir / f"sample_{index:03d}.wav"
            result = adapter.synthesize(sentence, path)
            results.append(
                {
                    "text": sentence,
                    "path": result.path,
                    "duration_seconds": result.duration_seconds,
                    "inference_seconds": result.inference_seconds,
                    "rtf": result.rtf,
                }
            )
            print(
                f"  {index}/{len(sentences)} dur={result.duration_seconds:.2f}s "
                f"rtf={result.rtf:.2f}",
                flush=True,
            )
        report["status"] = "ok"
        report["rtf_mean"] = float(np.mean([item["rtf"] for item in results]))
        report["rtf_p95"] = float(np.percentile([item["rtf"] for item in results], 95))
        report["duration_mean"] = float(np.mean([item["duration_seconds"] for item in results]))
        report["total_seconds"] = time.perf_counter() - started
        report["examples"] = results

        if not args.skip_roundtrip and results:
            try:
                report["roundtrip"] = roundtrip(
                    [item["text"] for item in results],
                    [Path(item["path"]) for item in results],
                )
                report["roundtrip_wer"] = report["roundtrip"]["wer"]
                report["roundtrip_cer"] = report["roundtrip"]["cer"]
            except Exception as error:  # pragma: no cover - optional step
                report["roundtrip_error"] = str(error)
    except Exception as error:
        report["status"] = "blocked"
        report["error"] = str(error)
        print(f"TTS blocked: {error}", flush=True)

    write_json(args.reports / "tts_evaluation.json", report)
    print(f"Saved: {args.reports / 'tts_evaluation.json'}")


if __name__ == "__main__":
    main()
