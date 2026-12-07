
"""Pretrained Whisper speech recognition adapter."""

import os
from pathlib import Path

from faster_whisper import WhisperModel


ROOT_DIR = Path(__file__).resolve().parents[2]

CACHE_DIR = ROOT_DIR / "models" / "hf-cache" / "hub"


class WhisperAdapter:

    def __init__(
        self,
        model_size="base",
        device="cpu",
        compute_type="int8"
    ):

        self.model_size = model_size

        CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"Loading Whisper {model_size}...")

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=min(4, os.cpu_count() or 1),
            download_root=str(CACHE_DIR)
        )

        print("Whisper is ready.")

    def transcribe(self, audio, language=None):

        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=3,
            vad_filter=True,
            condition_on_previous_text=False
        )

        results = []

        for segment in segments:

            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })

        text = " ".join(
            item["text"] for item in results
        ).strip()

        return {
            "text": text,
            "language": info.language,
            "language_probability": (
                info.language_probability
                if language is None
                else None
            ),
            "duration": info.duration,
            "segments": results,
            "model": f"whisper-{self.model_size}"
        }
