"""Local passenger UI; existing RAG and Transformer are loaded on demand."""
import os
import logging
import tempfile
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.asr import airport

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get('AEROASSIST_MODEL_DIR', ROOT / 'models/aeroassist-transformer-v2-10k-adapted'))
ASR_MODEL = os.environ.get('AEROASSIST_ASR_MODEL', 'TheBiggyBang/whisper-small-tunisian-derja-ct2')
ASR_CACHE = os.environ.get('AEROASSIST_ASR_CACHE', str(ROOT / 'models/hf-cache'))
MAX_AUDIO = 12 * 1024 * 1024
# Speech recognition switches (set to 0/1 before launching to compare):
#   AEROASSIST_ASR_THREADS     CPU threads for Whisper (default: half the logical cores)
#   AEROASSIST_ASR_TIMESTAMPS  1 = decode with timestamp tokens (old behaviour; makes the
#                              fine-tuned model repeat itself)
#   AEROASSIST_ASR_PROMPT      1 = give Whisper an airport example sentence (off by
#                              default: it can confuse some models, test before using)
#   AEROASSIST_ASR_POSTPROCESS 0 = keep numbers/letters as words ("سبعة مية" not "700")
ASR_THREADS = int(os.environ.get('AEROASSIST_ASR_THREADS', max(2, (os.cpu_count() or 4) // 2)))
ASR_TIMESTAMPS = os.environ.get('AEROASSIST_ASR_TIMESTAMPS', '0') == '1'
ASR_PROMPT = os.environ.get('AEROASSIST_ASR_PROMPT', '0') == '1'
ASR_POSTPROCESS = os.environ.get('AEROASSIST_ASR_POSTPROCESS', '1') != '0'
app = FastAPI(title='AeroAssist Passenger API')
log = logging.getLogger(__name__)
_chat_lock, _asr_lock = Lock(), Lock()
_pipeline = None
_whisper = None

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.transformer.inference import TransformerGenerator
        from src.rag.transformer_generation import TransformerRAG
        generator = TransformerGenerator(model_dir=MODEL_DIR, threads=2)
        generator.load()
        _pipeline = TransformerRAG(generator=generator)
    return _pipeline


def get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(ASR_MODEL, device='cpu', compute_type='int8', cpu_threads=ASR_THREADS,
                                download_root=ASR_CACHE, local_files_only=True)
    return _whisper


@app.get('/api/status')
def status():
    found = all((MODEL_DIR / f).is_file() for f in ('model.pt', 'tokenizer.json'))
    return {'api': 'online', 'checkpoint_present': found, 'model_loaded': _pipeline is not None,
            'model': MODEL_DIR.name, 'experimental': True, 'asr_loaded': _whisper is not None}


@app.post('/api/chat')
def chat(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, 'Enter a question.')
    if not status()['checkpoint_present']:
        raise HTTPException(503, 'The Transformer checkpoint is not available. Finish training and verify AEROASSIST_MODEL_DIR.')
    try:
        with _chat_lock:
            result = get_pipeline().answer(question, top_k=3)
        return {'answer': result['answer'], 'status': result['status'], 'experimental': True,
                'sources': result.get('sources', [])}
    except Exception:
        log.exception('Generation failed')
        raise HTTPException(503, 'The AI pipeline could not answer. Check the backend terminal, RAG index and model files.')


@app.post('/api/transcribe')
def transcribe(audio: UploadFile = File(...)):
    # Sync endpoint runs outside the event loop. Temporary audio is never retained.
    content = audio.file.read(MAX_AUDIO + 1)
    audio.file.close()
    if not content or len(content) > MAX_AUDIO:
        raise HTTPException(413, 'Audio must be non-empty and smaller than 12 MB.')
    mime = (audio.content_type or '').split(';')[0]
    suffix = {'audio/webm': '.webm', 'video/webm': '.webm', 'audio/ogg': '.ogg',
              'audio/mp4': '.mp4', 'audio/wav': '.wav', 'audio/x-wav': '.wav'}.get(mime)
    if not suffix:
        raise HTTPException(415, 'Unsupported audio format.')
    try:
        with tempfile.TemporaryDirectory(prefix='aeroassist-') as directory:
            path = Path(directory) / ('recording' + suffix)
            path.write_bytes(content)
            with _asr_lock:
                segments, _ = get_whisper().transcribe(str(path), language='ar', task='transcribe',
                    beam_size=3, temperature=[0.0, 0.2, 0.4, 0.6], vad_filter=True,
                    condition_on_previous_text=False, without_timestamps=not ASR_TIMESTAMPS,
                    # retry only when the output loops; Derja often scores low confidence,
                    # and retrying on that turns good sentences into random words
                    log_prob_threshold=None,
                    initial_prompt=airport.PROMPT if ASR_PROMPT else None)
                raw = ' '.join(s.text.strip() for s in segments).strip()
        text = airport.postprocess(raw) if ASR_POSTPROCESS else raw
        return {'text': text, 'raw_text': raw}
    except Exception:
        log.exception('Transcription failed')
        raise HTTPException(503, 'Speech recognition failed. Check the local Whisper model and backend terminal.')


app.mount('/', StaticFiles(directory=Path(__file__).parent / 'static', html=True), name='passenger-ui')
