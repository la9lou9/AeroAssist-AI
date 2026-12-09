"""Optional XTTS adapter for Tunisian Darija.

Coqui TTS is an optional dependency because it is heavy and has its own
transformers/torchaudio constraints.  The adapter is intentionally lazy: the
API and tests import this module without loading a 1.9 GB model.

Model candidate: ``lahouarsamir/xtts-tunisian-derja`` (XTTS-v2 fine-tune,
reference.wav included).  Check the model card and the Coqui CPML licence
before any non-research use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "lahouarsamir/xtts-tunisian-derja"


@dataclass
class SynthesisResult:
    path: str
    duration_seconds: float
    inference_seconds: float
    rtf: float
    model_id: str


class XTTSAdapter:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None):
        self.model_id = model_id
        self.device = device or "cuda"
        self._tts = None
        self._reference = None

    def _load(self) -> None:
        try:
            from huggingface_hub import hf_hub_download
            from TTS.api import TTS
        except Exception as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Coqui TTS is not installed. Install a compatible TTS build in a "
                "separate environment before running TTS evaluation. "
                f"Original error: {error}"
            ) from error

        model_path = hf_hub_download(self.model_id, "model.pth")
        config_path = hf_hub_download(self.model_id, "config.json")
        self._reference = hf_hub_download(self.model_id, "reference.wav")
        self._tts = TTS(model_path=model_path, config_path=config_path).to(self.device)

    def synthesize(self, text: str, output: Path, language: str = "ar") -> SynthesisResult:
        if self._tts is None:
            self._load()
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        self._tts.tts(
            text=text,
            speaker_wav=self._reference,
            language=language,
            file_path=str(output),
        )
        inference = time.perf_counter() - started

        import soundfile as sf

        values, sample_rate = sf.read(output)
        duration = len(values) / sample_rate
        return SynthesisResult(
            path=str(output),
            duration_seconds=duration,
            inference_seconds=inference,
            rtf=inference / duration if duration else float("inf"),
            model_id=self.model_id,
        )


DEFAULT_EDGE_VOICE = "ar-TN-ReemNeural"


class EdgeTTSAdapter:
    """Lightweight Tunisian-Arabic neural TTS (0 GB VRAM) via edge-tts."""

    file_extension = ".mp3"
    media_type = "audio/mpeg"

    def __init__(self, voice: str = DEFAULT_EDGE_VOICE):
        self.voice = voice

    async def async_synthesize(self, text: str, output: Path) -> SynthesisResult:
        import edge_tts

        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        communicate = edge_tts.Communicate(text=text, voice=self.voice)
        await communicate.save(str(output))
        inference = time.perf_counter() - started
        return SynthesisResult(
            path=str(output),
            duration_seconds=0.0,
            inference_seconds=inference,
            rtf=0.0,
            model_id=f"edge-tts:{self.voice}",
        )

    def synthesize(self, text: str, output: Path) -> SynthesisResult:
        import asyncio

        return asyncio.run(self.async_synthesize(text, output))


FISH_API_URL = "https://api.fish.audio/v1/tts"
DEFAULT_FISH_MODEL = "s3-pro-free"


class FishAudioAdapter:
    """Cloud TTS via the Fish Audio API (voice cloned from ``FISH_VOICE_ID``).

    Configuration comes from the environment / ``.env`` (never hard-coded):
    ``FISH_API_KEY`` (required), ``FISH_TTS_MODEL`` and ``FISH_VOICE_ID``.
    The text is sent to a third-party service: no personal data should be
    synthesised through it.
    """

    file_extension = ".mp3"
    media_type = "audio/mpeg"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        voice_id: str | None = None,
        timeout: float | None = None,
    ):
        import os

        from src.v2.nlg import _load_dotenv

        _load_dotenv()
        # s3-pro-free is queued server-side: ~60 s measured for one sentence.
        timeout = timeout or float(os.environ.get("FISH_TIMEOUT", "120"))
        self.api_key = (api_key or os.environ.get("FISH_API_KEY", "")).strip()
        self.model = (model or os.environ.get("FISH_TTS_MODEL", DEFAULT_FISH_MODEL)).strip()
        self.voice_id = (voice_id or os.environ.get("FISH_VOICE_ID", "")).strip()
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("FISH_API_KEY is not set (add it to .env)")

    async def async_synthesize(self, text: str, output: Path) -> SynthesisResult:
        import httpx

        payload = {"text": text, "format": "mp3"}
        if self.voice_id:
            payload["reference_id"] = self.voice_id
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "model": self.model,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(FISH_API_URL, json=payload, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"Fish Audio HTTP {response.status_code}: {response.text[:300]}")
        output.write_bytes(response.content)
        inference = time.perf_counter() - started
        return SynthesisResult(
            path=str(output),
            duration_seconds=0.0,
            inference_seconds=inference,
            rtf=0.0,
            model_id=f"fish-audio:{self.model}:{self.voice_id or 'default'}",
        )

    def synthesize(self, text: str, output: Path) -> SynthesisResult:
        import asyncio

        return asyncio.run(self.async_synthesize(text, output))


SILMA_MODEL_ID = "Ghazouaniwala/silma-tts-derja"
SILMA_REF_TEXT = "عسلامة، باب الرحلة متاعك هو A12."
SILMA_MODEL_CFG = dict(dim=768, depth=18, heads=12, ff_mult=2, text_dim=512, conv_layers=4)


class SilmaTTSAdapter:
    """Local Tunisian-Darija F5-TTS adapter (Ghazouaniwala/silma-tts-derja)."""

    file_extension = ".wav"
    media_type = "audio/wav"

    def __init__(
        self,
        model_id: str = SILMA_MODEL_ID,
        ref_audio: Path | None = None,
        ref_text: str = SILMA_REF_TEXT,
        device: str | None = None,
        nfe_step: int = 16,
    ):
        self.model_id = model_id
        self.device = device
        self.ref_text = ref_text
        self.nfe_step = nfe_step
        root = Path(__file__).resolve().parents[2]
        self.ref_audio = ref_audio or (root / "data" / "processed" / "v2" / "tts" / "silma_ref_tn.wav")
        self._model = None
        self._vocoder = None

    def _ensure_reference(self) -> tuple[Path, str]:
        if self.ref_audio.exists():
            return self.ref_audio, self.ref_text
        try:
            import av
            import numpy as np
            import soundfile as sf

            tmp_mp3 = self.ref_audio.with_suffix(".mp3")
            EdgeTTSAdapter().synthesize(self.ref_text, tmp_mp3)
            container = av.open(str(tmp_mp3))
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=24000)
            pcm = np.concatenate(
                [r.to_ndarray().reshape(-1) for f in container.decode(audio=0) for r in resampler.resample(f)]
            )
            self.ref_audio.parent.mkdir(parents=True, exist_ok=True)
            sf.write(self.ref_audio, pcm, 24000)
            return self.ref_audio, self.ref_text
        except Exception:
            from importlib.resources import files

            fallback_ref = Path(str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav")))
            return fallback_ref, "some call me nature, others call me mother nature."

    def _load(self) -> None:
        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = hf_hub_download(self.model_id, "model.pt")
        vocab_path = hf_hub_download(self.model_id, "vocab.txt")
        self._vocoder = load_vocoder(vocoder_name="vocos", is_local=False, local_path=None, device=self.device)
        self._model = load_model(
            DiT,
            SILMA_MODEL_CFG,
            ckpt_path=ckpt_path,
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            use_ema=False,
            device=self.device,
        )

    def synthesize(self, text: str, output: Path) -> SynthesisResult:
        import soundfile as sf
        from f5_tts.infer.utils_infer import infer_process

        if self._model is None or self._vocoder is None:
            self._load()
        ref_path, ref_text = self._ensure_reference()
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        audio, sr, _ = infer_process(
            str(ref_path),
            ref_text,
            text,
            self._model,
            self._vocoder,
            mel_spec_type="vocos",
            device=self.device,
            nfe_step=self.nfe_step,
        )
        inference = time.perf_counter() - started
        sf.write(output, audio, sr)
        duration = float(len(audio)) / sr if sr else 0.0
        return SynthesisResult(
            path=str(output),
            duration_seconds=duration,
            inference_seconds=inference,
            rtf=inference / duration if duration else float("inf"),
            model_id=self.model_id,
        )

    async def async_synthesize(self, text: str, output: Path) -> SynthesisResult:
        import asyncio

        return await asyncio.to_thread(self.synthesize, text, output)
