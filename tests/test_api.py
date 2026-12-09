"""FastAPI + WebSocket landmark hattı testleri."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import MAX_MESSAGE_BYTES, create_app, process_message
from src.preprocessing.schema import PayloadError

FIXTURE = Path(__file__).parent / "fixtures" / "landmark_sample.json"
FRAMES = {f["name"]: f for f in json.loads(FIXTURE.read_text())["frames"]}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(web_dir=None))


def _payload(name: str) -> dict:
    return copy.deepcopy(FRAMES[name]["input"])


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.parametrize("name", sorted(FRAMES))
def test_fixture_frames_are_acknowledged(client: TestClient, name: str) -> None:
    payload = _payload(name)
    expected_valid = any(FRAMES[name]["expected"]["mask"])
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps(payload))
        msg = ws.receive_json()
    assert msg["type"] == "ack"
    assert msg["frame"] == 1
    assert msg["ts"] == payload["ts"]
    assert msg["valid"] is expected_valid
    assert msg["prediction"] is None
    assert msg["server_ms"] >= 0


def test_groups_reflect_detected_parts(client: TestClient) -> None:
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps(_payload("missing_left_hand")))
        groups = ws.receive_json()["groups"]
    assert groups == {"pose": True, "left_hand": False, "right_hand": True}


def test_groups_kept_when_frame_is_invalid(client: TestClient) -> None:
    # Omuz yoksa normalizasyon kareyi geçersiz sayar ama el yine de raporlanır.
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps(_payload("no_pose")))
        msg = ws.receive_json()
    assert msg["valid"] is False
    assert msg["groups"] == {"pose": False, "left_hand": True, "right_hand": False}


@pytest.mark.parametrize(
    "raw, fragment",
    [
        ("not json", "invalid JSON"),
        (json.dumps([1, 2, 3]), "JSON object"),
        (json.dumps({"ts": 1}), "missing keys"),
        (json.dumps({**FRAMES["full_frame"]["input"], "extra": 1}), "unknown keys"),
        (json.dumps({**FRAMES["full_frame"]["input"], "ts": -5}), "'ts'"),
        (json.dumps({**FRAMES["full_frame"]["input"], "aspect_ratio": 0}), "aspect_ratio"),
        (json.dumps({**FRAMES["full_frame"]["input"], "left_hand": [[0, 0, 0]]}), "left_hand"),
    ],
)
def test_bad_frames_return_error_and_keep_connection(
    client: TestClient, raw: str, fragment: str
) -> None:
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(raw)
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["frame"] == 1
        assert fragment in err["detail"]
        # Bağlantı açık kalır; sonraki geçerli kare işlenir.
        ws.send_text(json.dumps(_payload("full_frame")))
        ok = ws.receive_json()
    assert ok["type"] == "ack"
    assert ok["frame"] == 2


def test_non_finite_values_are_rejected(client: TestClient) -> None:
    # JSON standardı NaN içermez ama Python json modülü kabul eder.
    payload = _payload("full_frame")
    payload["pose"][0][0] = float("nan")
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps(payload))
        err = ws.receive_json()
    assert err["type"] == "error"
    assert "finite" in err["detail"]


def test_binary_message_is_rejected(client: TestClient) -> None:
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_bytes(b"\x00\x01")
        err = ws.receive_json()
    assert err["type"] == "error"
    assert "binary" in err["detail"]


def test_oversized_message_is_rejected() -> None:
    with pytest.raises(PayloadError, match="larger than"):
        process_message(" " * (MAX_MESSAGE_BYTES + 1))


def test_frame_counter_increments(client: TestClient) -> None:
    with client.websocket_connect("/ws/landmarks") as ws:
        frames = []
        for name in ("full_frame", "wide_16x9", "full_pose_33"):
            ws.send_text(json.dumps(_payload(name)))
            frames.append(ws.receive_json()["frame"])
    assert frames == [1, 2, 3]


def test_static_page_is_served(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>t</title>")
    client = TestClient(create_app(web_dir=tmp_path))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<title>t</title>" in resp.text
    # Statik sayfa API yollarını gölgelememeli.
    assert client.get("/health").json() == {"status": "ok"}
