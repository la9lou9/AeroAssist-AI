
"""Speech recognition with Tunisian Derja Whisper."""

import os
import time

from pathlib import Path

from faster_whisper import WhisperModel


ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = ROOT / "models" / "hf-cache" / "hub"

# Set AEROASSIST_ASR_MODEL to a local folder or Hub id to use the model
# fine-tuned with src/asr/finetune (CTranslate2 format).
DERJA_MODEL = os.environ.get(
    "AEROASSIST_ASR_MODEL",
    "TheBiggyBang/whisper-small-tunisian-derja-ct2"
)


class WhisperAdapter:

    def __init__(
        self,
        model_size=DERJA_MODEL,
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=False
    ):

        self.model_id = model_size

        self.device = device

        self.compute_type = compute_type

        self.cpu_threads = cpu_threads

        self.local_files_only = local_files_only

        self.model = None

    def load(self):

        if self.model is not None:
            return

        CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            f"Loading Whisper: {self.model_id}",
            flush=True
        )

        self.model = WhisperModel(
            self.model_id,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            num_workers=1,
            download_root=str(CACHE_DIR),
            local_files_only=self.local_files_only
        )

        print("Whisper model ready.", flush=True)

    def transcribe(self, audio, language=None):

        self.load()

        if language is None:

            if self.model_id == DERJA_MODEL:

                language = "ar"

        if hasattr(audio, "seek"):

            audio.seek(0)

        start = time.perf_counter()

        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=3,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False
        )

        results = []

        for segment in segments:

            text = segment.text.strip()

            if not text:
                continue

            results.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": text
            })

        transcription = " ".join(
            segment["text"]
            for segment in results
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "text": transcription,
            "language": info.language,
            "language_probability": (
                float(info.language_probability)
            ),
            "language_forced": language is not None,
            "duration": round(info.duration, 3),
            "segments": results,
            "model": self.model_id,
            "device": self.device,
            "latency_ms": round(latency_ms, 2)
        }
