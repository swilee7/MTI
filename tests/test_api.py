"""Tests du service mti-api (MediaPipe réel, images sans personne)."""
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import services.api.main as api  # noqa: E402
from services.api.sessions import SessionStore  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "store", SessionStore(tmp_path))
    return TestClient(api.app)


def _jpeg(value=120):
    ok, buf = cv2.imencode(".jpg", np.full((480, 640, 3), value, np.uint8))
    return buf.tobytes()


def test_health_and_exercises(client):
    assert client.get("/health").json()["status"] == "ok"
    names = {e["name"] for e in client.get("/exercises").json()}
    assert {"squat", "pushup", "lunge"} <= names


def test_live_websocket_roundtrip(client):
    with client.websocket_connect("/live?exercise=squat&sets=1&reps=2", headers={"origin": "http://localhost:8501"}) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        sid = ready["session_id"]
        for _ in range(3):
            ws.send_bytes(_jpeg())
            state = ws.receive_json()
            assert state["type"] == "frame" and state["started"] is False
            img = cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            assert img.shape == (480, 640, 3)
        ws.send_bytes(b"pas une image")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "stop"})
        summary = ws.receive_json()
        assert summary["type"] == "summary" and summary["summary"]["total_reps"] == 0
    meta = client.get(f"/sessions/{sid}").json()
    assert meta["status"] == "done" and meta["kind"] == "live"
    assert "summary.json" in meta["files"]
    assert client.get("/sessions", params={"kind": "live"}).json()[0]["id"] == sid


def test_live_rejects_foreign_origin(client):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/live", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    assert exc.value.code == 1008


def test_video_job(client, tmp_path):
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(30):
        w.write(np.full((480, 640, 3), 100 + i, np.uint8))
    w.release()
    with open(path, "rb") as f:
        r = client.post("/videos", files={"file": ("clip.mp4", f, "video/mp4")}, data={"exercise": "pushup"})
    assert r.status_code == 202
    sid = r.json()["session_id"]
    for _ in range(120):
        meta = client.get(f"/sessions/{sid}").json()
        if meta["status"] != "running":
            break
        time.sleep(0.25)
    assert meta["status"] == "done", meta
    assert "annotated.mp4" in meta["files"]
    assert client.get(f"/sessions/{sid}/files/annotated.mp4").content[:12].find(b"ftyp") >= 0
    assert not list((api.store.dir(sid)).glob("input*")), "la vidéo brute doit être supprimée"


def test_rejects_bad_inputs(client):
    assert client.post("/videos", files={"file": ("x.txt", b"abc")}, data={"exercise": "squat"}).status_code == 415
    assert client.post("/videos", files={"file": ("x.mp4", b"abc")}, data={"exercise": "nope"}).status_code == 404
    assert client.get("/sessions/../../etc").status_code == 404
    assert client.get("/sessions/abcdef123456/files/meta.json").status_code == 404
