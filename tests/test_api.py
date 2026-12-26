"""FastAPI + WebSocket landmark hattı testleri."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import MAX_MESSAGE_BYTES, create_app, process_message
from src.api.inference import GENERAL_SCENARIO, Recognizer, Scenario
from src.api.segmenter import LIVE_CONFIG, SegmenterConfig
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
    assert msg["segment"] == "idle"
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
        for name in ("full_frame", "wide_16x9", "full_pose_33"):
            ws.send_text(json.dumps(_payload(name)))
        frames = [m["frame"] for m in _drain(ws) if m["type"] == "ack"]
    assert frames == [1, 2, 3]


def test_static_page_is_served(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>t</title>")
    client = TestClient(create_app(web_dir=tmp_path))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<title>t</title>" in resp.text
    # Statik sayfa API yollarını gölgelememeli.
    assert client.get("/health").json() == {"status": "ok"}


# --- İşaret kırpma ve tahmin -------------------------------------------

STEP = 33


class FixedPredictor:
    labels = ("a", "b", "c")

    def __init__(self, logits=(4.0, 0.0, 0.0)):
        self.logits = np.asarray(logits, dtype=np.float64)

    def predict_logits(self, landmarks, mask):
        return self.logits


def _client(predictor=None, scenarios=()) -> TestClient:
    rec = Recognizer(predictor or FixedPredictor(), list(scenarios), general_threshold=0.5)
    # Bu testler API akışını sınar; fixture karesi hareketsiz olduğu için
    # yalnızca görünürlüğe bakan kural kullanılır. Canlı ayar ayrıca test edilir.
    return TestClient(create_app(web_dir=None, recognizer=rec, segmenter_config=SegmenterConfig()))


def _drain(ws) -> list[dict]:
    """Gönderilen her şeyin yanıtını toplar.

    Sunucu mesajları sırayla işler; sona bilinmeyen bir kontrol mesajı
    gönderilir ve onun hata yanıtı gelene kadar okunur.
    """
    ws.send_text(json.dumps({"type": "__sync__"}))
    out = []
    while True:
        msg = ws.receive_json()
        if msg["type"] == "error" and "__sync__" in msg["detail"]:
            return out
        out.append(msg)


def _run_sign(ws, active_frames=15, idle_frames=12, t0=1_000_000):
    """Bir işaret yapar; ack dışındaki mesajları sırayla döner."""
    pattern = [True] * active_frames + [False] * idle_frames
    for i, active in enumerate(pattern):
        payload = _payload("full_frame")
        payload["ts"] = t0 + i * STEP
        if not active:
            payload["left_hand"] = None
            payload["right_hand"] = None
        ws.send_text(json.dumps(payload))
    msgs = _drain(ws)
    assert sum(m["type"] == "ack" for m in msgs) == len(pattern)
    return [m for m in msgs if m["type"] != "ack"]


def test_sign_is_segmented_and_predicted() -> None:
    client = _client()
    with client.websocket_connect("/ws/landmarks") as ws:
        events = _run_sign(ws)
    start, pred = events
    assert start == {"type": "segment", "state": "start", "ts": 1_000_000}
    assert pred["type"] == "prediction"
    assert pred["status"] == "recognized"
    assert pred["label"] == "a"
    assert pred["scenario"] == GENERAL_SCENARIO
    assert pred["clip"]["frames"] == 15
    assert pred["clip"]["ts_start"] == 1_000_000
    assert pred["clip"]["ts_end"] == 1_000_000 + 14 * STEP
    assert pred["clip"]["end_reason"] == "hands_down"
    assert pred["server_ms"] >= pred["model_ms"] >= 0


def test_frame_gap_ends_clip_and_is_reported() -> None:
    # Kayıt sırasında uzun kare boşluğu: klip boşluktan önce biter, neden istemciye gider.
    client = _client()
    with client.websocket_connect("/ws/landmarks") as ws:
        t0 = 1_000_000
        for i in range(15):
            payload = _payload("full_frame")
            payload["ts"] = t0 + i * STEP
            ws.send_text(json.dumps(payload))
        payload = _payload("full_frame")
        payload["ts"] = t0 + 14 * STEP + 5400
        ws.send_text(json.dumps(payload))
        events = [m for m in _drain(ws) if m["type"] != "ack"]
    start, pred = events
    assert start["state"] == "start"
    assert pred["clip"]["end_reason"] == "frame_gap"
    assert pred["clip"]["frames"] == 15
    assert pred["clip"]["ts_end"] == t0 + 14 * STEP


def test_ack_reports_recording_state() -> None:
    client = _client()
    with client.websocket_connect("/ws/landmarks") as ws:
        payload = _payload("full_frame")
        ws.send_text(json.dumps(payload))
        assert ws.receive_json()["segment"] == "idle"
        payload["ts"] += STEP
        ws.send_text(json.dumps(payload))
        ack, start = _drain(ws)
        assert ack["segment"] == "recording"
        assert start["state"] == "start"


def test_low_confidence_prediction_asks_to_repeat() -> None:
    client = _client(FixedPredictor((0.1, 0.0, 0.0)))
    with client.websocket_connect("/ws/landmarks") as ws:
        _, pred = _run_sign(ws)
    assert pred["status"] == "repeat"
    assert pred["label"] is None


def test_set_scenario_changes_filter() -> None:
    client = _client(FixedPredictor((4.0, 1.0, 0.0)), [Scenario("s", ("b", "c"), threshold=0.5)])
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps({"type": "set_scenario", "scenario": "s"}))
        ack = ws.receive_json()
        assert ack == {"type": "scenario", "scenario": "s", "labels": ["b", "c"], "threshold": 0.5}
        _, pred = _run_sign(ws)
    assert pred["scenario"] == "s"
    assert pred["label"] == "b"


def test_set_scenario_drops_partial_sign() -> None:
    client = _client()
    with client.websocket_connect("/ws/landmarks") as ws:
        payload = _payload("full_frame")
        for i in range(2):
            payload["ts"] = 1000 + i * STEP
            ws.send_text(json.dumps(payload))
        assert [m.get("state") for m in _drain(ws)] == [None, None, "start"]
        ws.send_text(json.dumps({"type": "set_scenario", "scenario": GENERAL_SCENARIO}))
        assert ws.receive_json()["type"] == "scenario"
        payload["ts"] = 1000 + 2 * STEP
        ws.send_text(json.dumps(payload))
        assert ws.receive_json()["segment"] == "idle"


@pytest.mark.parametrize(
    "message, fragment",
    [
        ({"type": "set_scenario", "scenario": "nope"}, "unknown scenario"),
        ({"type": "set_scenario"}, "unknown scenario"),
        ({"type": "set_scenario", "scenario": []}, "unknown scenario"),
        ({"type": "set_scenario", "scenario": {}}, "unknown scenario"),
        ({"type": "dance"}, "unknown message type"),
    ],
)
def test_bad_control_messages(message, fragment) -> None:
    with _client().websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps(message))
        err = ws.receive_json()
    assert err["type"] == "error"
    assert fragment in err["detail"]


def test_model_failure_does_not_drop_connection() -> None:
    class Broken(FixedPredictor):
        def predict_logits(self, landmarks, mask):
            raise RuntimeError("boom")

    with _client(Broken()).websocket_connect("/ws/landmarks") as ws:
        _, err = _run_sign(ws)
        assert err["type"] == "error"
        assert "prediction failed: boom" in err["detail"]
        ws.send_text(json.dumps(_payload("full_frame") | {"ts": 9_000_000}))
        assert ws.receive_json()["type"] == "ack"


def test_scenarios_endpoint() -> None:
    client = _client(scenarios=[Scenario("s", ("b", "c"), threshold=0.7)])
    data = client.get("/scenarios").json()
    assert data["default"] == GENERAL_SCENARIO
    assert data["placeholder_model"] is False
    assert data["end_gap_ms"] == LIVE_CONFIG.end_gap_ms
    assert data["scenarios"] == [
        {"name": GENERAL_SCENARIO, "num_labels": 3, "labels": ["a", "b", "c"], "threshold": 0.5},
        {"name": "s", "num_labels": 2, "labels": ["b", "c"], "threshold": 0.7},
    ]


def _moving_sign(ws, moving=20, still=15, t0=3_000_000, dx=0.015) -> list[dict]:
    """Sol el her karede dx kadar kayar (~2 omuz genişliği / s), sonra durur."""
    for i in range(moving + still):
        payload = _payload("full_frame")
        payload["ts"] = t0 + i * STEP
        payload["right_hand"] = None
        shift = dx * min(i, moving)
        payload["left_hand"] = [[x + shift, y, z] for x, y, z in payload["left_hand"]]
        ws.send_text(json.dumps(payload))
    return [m for m in _drain(ws) if m["type"] != "ack"]


def test_live_app_needs_hand_motion_to_segment() -> None:
    # Canlı varsayılan (LIVE_CONFIG): kadrajda duran el işaret başlatmaz.
    client = TestClient(create_app(web_dir=None))
    with client.websocket_connect("/ws/landmarks") as ws:
        assert _run_sign(ws, active_frames=60, idle_frames=0) == []
        events = _moving_sign(ws)
    kinds = [(m["type"], m.get("state")) for m in events]
    assert kinds == [("segment", "start"), ("prediction", None)]
    clip = events[1]["clip"]
    assert clip["end_reason"] == "hands_down"
    # El kadrajda kalmasına rağmen işaret hareket bitince biter (4 s beklenmez).
    assert clip["duration_ms"] < 1000
