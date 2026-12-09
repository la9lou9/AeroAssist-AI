# Slim demo image: text chat, simulated flights and BM25 RAG.
#
#   docker build -t aeroassist-tn .
#   docker run --rm -p 8000:8000 aeroassist-tn
#
# STT/TTS need the full stack (torch, faster-whisper, edge-tts) and are not
# bundled here; see requirements-v2.txt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-demo.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-demo.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/knowledge ./data/knowledge
COPY data/processed/v2/airport.sqlite3 ./data/processed/v2/airport.sqlite3

RUN useradd --create-home --shell /bin/sh app && chown -R app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "src.v2.api:app", "--host", "0.0.0.0", "--port", "8000"]
