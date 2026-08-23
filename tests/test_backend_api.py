import cv2
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.backend.main import MAX_WS_FRAME_BYTES, app

client = TestClient(app)

_ok, _buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
assert _ok
SMALL_JPEG_FRAME = _buf.tobytes()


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


def test_ws_live_rejects_disallowed_origin():
    try:
        with client.websocket_connect("/ws/live", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_text()
        assert False, "connection should have been closed before accept"
    except WebSocketDisconnect as exc:
        assert exc.code == 1008


def test_ws_live_allows_known_origin():
    with client.websocket_connect("/ws/live", headers={"origin": "http://localhost:5173"}):
        pass  # connecting without an immediate disconnect is the assertion


def _patch_imdecode_counter(monkeypatch):
    """Replace cv2.imdecode with a call-counting stub that always succeeds.

    Used so oversized/rate-dropped-frame tests can assert on exactly how many
    frames reached imdecode, rather than inferring it from whether a response
    arrived — a garbage payload would fail real decoding regardless of
    whether the size/rate check ran, which would make that inference vacuous.
    """
    import src.backend.main as backend_main

    calls = []
    dummy_frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def fake_imdecode(arr, flags):
        calls.append(len(arr))
        return dummy_frame

    monkeypatch.setattr(backend_main.cv2, "imdecode", fake_imdecode)
    return calls


def test_ws_live_drops_oversized_frame_before_decoding(monkeypatch):
    calls = _patch_imdecode_counter(monkeypatch)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(b"0" * (MAX_WS_FRAME_BYTES + 1))
        ws.send_bytes(SMALL_JPEG_FRAME)
        msg = ws.receive_json()
        assert "landmarks" in msg
        # proves the oversized frame was rejected by the size check, before
        # ever reaching imdecode — not merely that it failed to decode
        assert calls == [len(SMALL_JPEG_FRAME)]


def test_ws_live_throttles_frames_above_rate_cap(monkeypatch):
    # Real elapsed time is not a reliable way to test this: real MediaPipe
    # processing of frame 1 (~40ms per this codebase's own comments in
    # src/cv/keypoints.py) is comparable to the 50ms throttle window itself,
    # so the wall-clock gap before frame 2 is checked isn't reliably
    # near-zero even with a fast stub — a prior version of this test relied
    # on real time.sleep() and was flaky for that reason. Instead, replace
    # the `time` name main.py sees with a fake clock returning fixed values
    # in a known sequence, so which frame falls inside vs. outside the
    # throttle window is deterministic rather than a race against real
    # scheduling.
    import src.backend.main as backend_main
    from src.cv.keypoints import FrameKeypoints, KeypointExtractor

    calls = []
    dummy_kp = FrameKeypoints(
        pose=np.zeros((33, 4), dtype=np.float32),
        left_hand=np.zeros((21, 3), dtype=np.float32),
        right_hand=np.zeros((21, 3), dtype=np.float32),
        pose_detected=False,
        left_hand_detected=False,
        right_hand_detected=False,
        face_detected=False,
    )

    def fake_process(self, frame_bgr):
        calls.append(1)
        return dummy_kp, None

    monkeypatch.setattr(KeypointExtractor, "process", fake_process)

    # frame 1 at t=100.0 (processed); frame 2 checked at the same t=100.0
    # (0.0s since last_processed < MIN_WS_FRAME_INTERVAL_S -> dropped);
    # frame 3 checked at t=200.0 (well past the window -> processed).
    fake_clock_values = iter([100.0, 100.0, 200.0])

    class _FakeTime:
        def monotonic(self):
            return next(fake_clock_values)

    monkeypatch.setattr(backend_main, "time", _FakeTime())

    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(SMALL_JPEG_FRAME)
        ws.send_bytes(SMALL_JPEG_FRAME)  # arrives within the throttle window, should be dropped
        first = ws.receive_json()
        assert "landmarks" in first
        assert len(calls) == 1  # proves the second frame was never processed

        ws.send_bytes(SMALL_JPEG_FRAME)
        second = ws.receive_json()
        assert "landmarks" in second
        assert len(calls) == 2  # the third frame, after the interval, was processed
