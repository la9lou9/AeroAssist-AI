"""Speech-to-text engine for Tunisian Darija (Whisper) with VAD and post-correction.

Pipeline::

    audio 16 kHz mono
      -> Silero VAD (ONNX shipped with faster-whisper, CPU): keep speech only,
         return "no speech" instead of letting Whisper hallucinate on silence
      -> windows of at most 28 s (Whisper reads 30 s at a time)
      -> Whisper generate (beam search, optional text prompt, forced language)
      -> non-destructive correction: the raw transcript is always kept, the
         corrected text and the list of applied corrections are returned next
         to it.

The decoding settings are chosen on a dev part of SLURP-TN by
``python -m src.v2.asr_tune`` and stored in ``models/v2/asr/decoding.json``;
the API loads that file when it exists.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MAX_WINDOW_S = 28.0

DEFAULT_MODEL_ID = "TheBiggyBang/whisper-small-tunisian-derja"
ROOT = Path(__file__).resolve().parents[2]
DECODING_PATH = ROOT / "models" / "v2" / "asr" / "decoding.json"

# Prompts condition Whisper's style (script choice for French words, domain
# vocabulary).  They are candidates; asr_tune keeps one only if it helps on dev.
PROMPTS = {
    # Neutral French fillers only: no word tied to a SLURP-TN domain (email,
    # weather, news, alarms, food...) so the dev score is not inflated.
    "codeswitch": "عسلامة، d'accord، normalement نكمل الخدمة توا، c'est bon merci.",
    "airport": (
        "عسلامة، الvol متاعي TU712 لباريس، وقتاش l'embarquement وفي أنا porte؟ "
        "عندي retard ولا annulé؟ الcheck-in في الterminal."
    ),
}


@dataclass
class DecodingConfig:
    # Defaults = settings selected by asr_tune on SLURP-TN dev (held-out WER 0.5263
    # vs 0.5378 before). models/v2/asr/decoding.json overrides them when present.
    language: str | None = None
    num_beams: int = 5
    no_repeat_ngram_size: int = 0
    use_vad: bool = True
    prompt: str | None = "airport"  # key of PROMPTS
    max_new_tokens: int = 128

    @classmethod
    def load(cls, path: Path = DECODING_PATH) -> "DecodingConfig":
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            known = {k: v for k, v in payload.get("config", payload).items() if k in cls.__dataclass_fields__}
            return cls(**known)
        return cls()


@dataclass
class Transcription:
    text: str
    raw_text: str
    corrections: list[dict] = field(default_factory=list)
    speech_detected: bool = True
    speech_seconds: float = 0.0
    windows: int = 0
    inference_seconds: float = 0.0
    model_id: str = DEFAULT_MODEL_ID
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- VAD


def speech_spans(audio: np.ndarray, *, min_silence_ms: int = 500, pad_ms: int = 300) -> list[tuple[int, int]]:
    """Speech regions (sample indices) from Silero VAD v6 bundled with faster-whisper."""

    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=pad_ms)
    stamps = get_speech_timestamps(audio, options, sampling_rate=SAMPLE_RATE)
    return [(int(s["start"]), int(s["end"])) for s in stamps]


def build_windows(audio: np.ndarray, spans: list[tuple[int, int]] | None) -> list[np.ndarray]:
    """Group speech spans into windows of at most MAX_WINDOW_S seconds."""

    limit = int(MAX_WINDOW_S * SAMPLE_RATE)
    if spans is None:
        return [audio[i : i + limit] for i in range(0, max(len(audio), 1), limit)]
    windows: list[np.ndarray] = []
    current: list[np.ndarray] = []
    length = 0
    for start, end in spans:
        piece = audio[start:end]
        while len(piece) > limit:  # a single very long span
            if current:
                windows.append(np.concatenate(current))
                current, length = [], 0
            windows.append(piece[:limit])
            piece = piece[limit:]
        if length + len(piece) > limit and current:
            windows.append(np.concatenate(current))
            current, length = [], 0
        current.append(piece)
        length += len(piece)
    if current:
        windows.append(np.concatenate(current))
    return windows


# ------------------------------------------------------------------ correction

# Airline prefixes of the simulated flight database (data/processed/v2/airport.sqlite3).
AIRLINE_CODES = {"AF", "AH", "AT", "AZ", "BJ", "EK", "IB", "LH", "MS", "QR", "SV", "TK", "TO", "TU", "U2"}

_EASTERN_DIGITS =str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Arabic-letter spellings of airline codes, only rewritten when digits follow.
_AIRLINE_SPELLINGS = {
    "TU": r"تي\s?يو",
    "BJ": r"بي\s?جي",
    "AF": r"[اأإ]ي\s?[اأإ]ف",
}

# French airport words that the training corpus writes ONLY in Latin script
# (checked on the V2 train split): map Arabic-script transliterations back.
_LATIN_ONLY_TERMS = {
    "embarquement": ["امبركمون", "انبركمون", "أمبركمون", "امباركمون", "انباركمون"],
    "retard": ["روتار", "ريتار", "رتار"],
    "annulé": ["انيلي", "أنيلي", "انولي", "انيلا"],
    "annulation": ["انيلاسيون", "أنيلاسيون", "انولاسيون"],
    "check-in": ["تشاك ان", "تشيك ان", "تشيكين", "شيك ان"],
}


def correct_transcript(text: str) -> tuple[str, list[dict]]:
    """Conservative, rule-based correction. Returns (corrected, applied rules)."""

    corrections: list[dict] = []

    def apply(pattern: str, repl, rule: str, value: str) -> str:
        def _sub(match: re.Match) -> str:
            new = repl(match) if callable(repl) else match.expand(repl)
            if new != match.group(0):
                corrections.append({"rule": rule, "from": match.group(0), "to": new})
            return new

        return re.sub(pattern, _sub, value)

    value = text
    if value.translate(_EASTERN_DIGITS) != value:
        corrections.append({"rule": "digits", "from": "٠-٩", "to": "0-9"})
        value = value.translate(_EASTERN_DIGITS)

    for code, spelling in _AIRLINE_SPELLINGS.items():
        value = apply(rf"(?<!\w){spelling}(?=\s*\d)", code, "airline_code", value)

    # "TU 7 1 2" / "tu712" -> "TU712" (the corpus always glues code and number).
    # Only airline codes present in the flight database; a lowercase code
    # ("to", "at", "tu" are also words) needs at least 3 digits.
    def _flight(match: re.Match) -> str:
        code, digits = match.group(1), re.sub(r"\s", "", match.group(2))
        if code.upper() not in AIRLINE_CODES or (not code.isupper() and len(digits) < 3):
            return match.group(0)
        return code.upper() + digits

    value = apply(r"(?<![A-Za-z])([A-Za-z][A-Za-z0-9])\s*(\d(?:\s?\d){1,3})(?!\d)", _flight, "flight_number", value)

    for latin, spellings in _LATIN_ONLY_TERMS.items():
        alternatives = "|".join(sorted((re.escape(s) for s in spellings), key=len, reverse=True))
        value = apply(rf"(?<!\w)(?:ال|ل)?(?:{alternatives})(?!\w)", latin, "latin_term", value)

    value = re.sub(r"\s+", " ", value).strip()
    return value, corrections


# --------------------------------------------------------------------- engine


class WhisperASR:
    """Hugging Face Whisper on GPU (fp16) or CPU, loaded once and reused."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device)
        self.model.eval()
        self._prompt_cache: dict[str, object] = {}

    def _prompt_ids(self, key: str | None):
        if not key:
            return None
        if key not in self._prompt_cache:
            ids = self.processor.get_prompt_ids(PROMPTS[key], return_tensors="pt")
            self._prompt_cache[key] = ids.to(self.device)
        return self._prompt_cache[key]

    def _decode_window(self, window: np.ndarray, config: DecodingConfig) -> str:
        import torch

        features = self.processor.feature_extractor(
            window, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True
        )
        kwargs = {
            "max_new_tokens": config.max_new_tokens,
            "num_beams": config.num_beams,
            "do_sample": False,
            "attention_mask": features.attention_mask.to(self.device),
        }
        if config.no_repeat_ngram_size:
            kwargs["no_repeat_ngram_size"] = config.no_repeat_ngram_size
        if config.language:
            kwargs["language"] = config.language
            kwargs["task"] = "transcribe"
        prompt_ids = self._prompt_ids(config.prompt)
        if prompt_ids is not None:
            kwargs["prompt_ids"] = prompt_ids
        with torch.no_grad():
            generated = self.model.generate(features.input_features.to(self.device, self.dtype), **kwargs)
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        if config.prompt and text.startswith(PROMPTS[config.prompt]):
            text = text[len(PROMPTS[config.prompt]) :].strip()
        return text

    def transcribe(self, audio: np.ndarray, config: DecodingConfig | None = None) -> Transcription:
        config = config or DecodingConfig()
        started = time.perf_counter()
        spans = None
        if config.use_vad:
            try:
                spans = speech_spans(audio)
            except ImportError:  # faster-whisper absent: decode without VAD
                config = replace(config, use_vad=False)
        if spans is not None and not spans:
            return Transcription(
                text="",
                raw_text="",
                speech_detected=False,
                inference_seconds=time.perf_counter() - started,
                model_id=self.model_id,
                config=asdict(config),
            )
        windows = [w for w in build_windows(audio, spans) if len(w) >= int(0.1 * SAMPLE_RATE)]
        raw = " ".join(t for t in (self._decode_window(w, config) for w in windows) if t).strip()
        text, corrections = correct_transcript(raw)
        speech = sum(e - s for s, e in spans) / SAMPLE_RATE if spans else len(audio) / SAMPLE_RATE
        return Transcription(
            text=text,
            raw_text=raw,
            corrections=corrections,
            speech_detected=True,
            speech_seconds=round(speech, 2),
            windows=len(windows),
            inference_seconds=time.perf_counter() - started,
            model_id=self.model_id,
            config=asdict(config),
        )
