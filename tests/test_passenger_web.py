from fastapi.testclient import TestClient
from src.passenger_web import api

client = TestClient(api.app)

def test_home_and_assets():
    assert 'AeroAssist AI' in client.get('/').text
    assert client.get('/app.js').status_code == 200
    assert client.get('/styles.css').status_code == 200

def test_chat_and_missing_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(api, 'MODEL_DIR', tmp_path)
    assert client.post('/api/chat', json={'question': 'test'}).status_code == 503
    (tmp_path/'model.pt').touch()
    (tmp_path/'tokenizer.json').touch()
    class Stub:
        def answer(self, question, top_k):
            assert question == 'قداش؟'
            return {'answer':'ما عنديش معلومات كافية.', 'status':'no_usable_context','sources':[]}
    monkeypatch.setattr(api, 'get_pipeline', lambda: Stub())
    response = client.post('/api/chat', json={'question':'قداش؟'})
    assert response.status_code == 200
    assert response.json()['experimental'] is True
    assert client.post('/api/chat', json={'question':' '}).status_code == 422

def test_transcription(monkeypatch):
    class Stub:
        def transcribe(self, path, **kwargs):
            from pathlib import Path
            assert Path(path).exists()
            class Segment:
                text = 'عسلامة'
            return [Segment()], None
    monkeypatch.setattr(api,'get_whisper',lambda:Stub())
    assert client.post('/api/transcribe', files={'audio':('x.webm',b'test','audio/webm')}).json()['text'] == 'عسلامة'
    assert client.post('/api/transcribe', files={'audio':('x.txt',b'test','text/plain')}).status_code == 415
