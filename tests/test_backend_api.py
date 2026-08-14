from fastapi.testclient import TestClient

from src.backend.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_signs_returns_full_lsa64_vocab():
    res = client.get("/api/signs")
    assert res.status_code == 200
    body = res.json()
    assert body["vocab_size"] == 64
    assert len(body["signs"]) == 64
    assert "LSA" in body["sign_language"]
    names = {s["name"] for s in body["signs"]}
    assert "Water" in names
    assert "Opaque" in names


def test_metrics_503_when_untrained(tmp_path, monkeypatch):
    import src.backend.main as backend_main

    monkeypatch.setattr(backend_main, "EVAL_REPORT_PATH", tmp_path / "does_not_exist.json")
    res = client.get("/api/metrics")
    assert res.status_code == 503


def test_tts_rejects_empty_text():
    res = client.post("/api/tts", json={"text": "   "})
    assert res.status_code == 400


def test_tts_produces_playable_audio():
    res = client.post("/api/tts", json={"text": "Testing the sign language speech pipeline."})
    assert res.status_code == 200
    audio_url = res.json()["audio_url"]
    assert audio_url.startswith("/api/audio/")

    audio_res = client.get(audio_url)
    assert audio_res.status_code == 200
    assert audio_res.content[:4] == b"RIFF"  # real WAV, not the raw AIFF pyttsx3 emits on macOS


def test_audio_endpoint_rejects_path_traversal():
    res = client.get("/api/audio/..%2F..%2Fetc%2Fpasswd")
    assert res.status_code == 404
