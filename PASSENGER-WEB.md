# AeroAssist AI — Passenger interface

A local, responsive passenger assistant using HTML, CSS and JavaScript served by FastAPI. No npm, external CDN, admin dashboard, database, or account required. Files are additive and do not modify training or existing model code.

## Launch (Windows PowerShell)

From your AeroAssist AI repository root, after extracting this archive:

```powershell
python -m pip install -r requirements-passenger-web.txt
$env:PYTHONUTF8="1"
python -m uvicorn src.passenger_web.api:app --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080. Use a second terminal while training. Do not send AI questions until the active training has finished. A checkpoint can exist during training; its presence does not imply readiness. Stop and restart the web server to load a different or newly trained checkpoint. No reloader required.

## Existing project dependencies

- `src/transformer/inference.py` exposing `TransformerGenerator(model_dir=..., threads=2)` and `load()`
- `src/rag/transformer_generation.py` exposing `TransformerRAG(generator=...)` and `answer(question, top_k=3)`
- Existing RAG index, existing model and tokenizer files, PyTorch, tokenizers, sacrebleu, and dependencies already used by the project.
- `faster-whisper` and the already downloaded Tunisian Whisper CT2 model for audio input. The API intentionally does not download models automatically.

The default Transformer directory is `models/aeroassist-transformer-v2-10k-cpu`. Override if necessary before launching:

```powershell
$env:AEROASSIST_MODEL_DIR = "$PWD\models\aeroassist-transformer-v2"
```

Whisper defaults to `TheBiggyBang/whisper-small-tunisian-derja-ct2` in `models/hf-cache`. If your cache location differs, set `AEROASSIST_ASR_CACHE` to the cache directory or set `AEROASSIST_ASR_MODEL` to the local CT2 snapshot directory containing `model.bin` and `config.json`:

```powershell
$env:AEROASSIST_ASR_MODEL = "C:\path\to\whisper-ct2-snapshot"
```

To find cached candidates: `Get-ChildItem models -Recurse -Filter model.bin | Select-Object FullName`.

## Behavior

Text questions use the existing RAG + Pointer Transformer integration, without made-up answers or placeholder statistics. RAG sources are shown when returned. Voice recording (up to 30 seconds) sends temporary audio to local Whisper, then displays the transcription for correction before submission. History is only stored in the page's memory; each question is independent on the server. Light/dark selection is persisted locally. Optional system Arabic speech playback is not a custom Tunisian Derja TTS; depending on the operating system, a local Arabic voice can be unavailable. No audio recording is retained by this application. Keep the server bound to localhost; it has no authentication. Use no real personal travel details when evaluating this experimental model.

Flight and airport operations shortcuts fill in questions only: no live flight API or agent is connected, NLU is not invoked in this version. Model responses may still be incorrect, even if the existing numeric check passes. The interface displays this limitation and backend failures. Check server terminal for technical errors. UI is in English with Tunisian Derja labels and RTL support.

## Smoke tests

`python -m pytest tests/test_passenger_web.py -q` (requires pytest and httpx already installed). Uses stubs, not real inference. To test actual inference, finish training, start server and send a question.
