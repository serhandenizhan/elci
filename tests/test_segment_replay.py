"""Oturum kaydı (session_recorder) ve yeniden oynatma (segment_replay) testleri."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.segment_replay import (
    Session,
    default_grid,
    evaluate,
    load_session,
    main,
    replay,
)
from src.api.segmenter import SegmenterConfig
from src.api.session_recorder import RECORD_DIR_ENV, SessionRecorder, record_dir_from_env
from src.preprocessing.schema import (
    LEFT_SHOULDER,
    NUM_LANDMARKS,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
)

STEP = 33
FIXTURE = Path(__file__).parent / "fixtures" / "landmark_sample.json"


def hand_frame(x: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Geçerli poz; x None değilse sağ el (x, 0.5) noktasında."""
    lm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    mask = np.zeros(NUM_LANDMARKS, dtype=bool)
    mask[POSE_SLICE] = True
    lm[LEFT_SHOULDER] = [0.5, 0.0, 0.0]
    lm[RIGHT_SHOULDER] = [-0.5, 0.0, 0.0]
    if x is not None:
        mask[RIGHT_HAND_SLICE] = True
        lm[RIGHT_HAND_SLICE, 0] = x
        lm[RIGHT_HAND_SLICE, 1] = 0.5
    return lm, mask


def resting_hands_session(signs: int = 3) -> Session:
    """Her işaret 1 s hareket; aralarda el kadrajda 3 s hareketsiz durur."""
    frames, x = [], 0.0
    for _ in range(signs):
        for _ in range(30):
            x += 0.05
            frames.append(hand_frame(x))
        frames.extend(hand_frame(x) for _ in range(90))
    ts = 1_000_000 + np.arange(len(frames), dtype=np.int64) * STEP
    lm = np.stack([f[0] for f in frames])
    mk = np.stack([f[1] for f in frames])
    return Session("synthetic", ts, lm, mk)


def test_recorder_round_trip(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path / "sessions")
    assert rec.save() is None  # boş oturum dosya bırakmaz
    for i in range(5):
        rec.add(1000 + i, *hand_frame(0.1 * i))
    path = rec.save()
    assert path is not None and path.suffix == ".npz"
    assert not list(path.parent.glob("*.tmp"))
    s = load_session(path)
    assert s.ts.tolist() == [1000, 1001, 1002, 1003, 1004]
    assert s.landmarks.shape == (5, NUM_LANDMARKS, 3)
    assert s.mask.shape == (5, NUM_LANDMARKS)
    assert s.landmarks[4, RIGHT_HAND_SLICE.start, 0] == pytest.approx(0.4)


def test_recorder_caps_frames(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path, max_frames=2)
    for i in range(4):
        rec.add(i, *hand_frame(None))
    assert len(rec) == 2
    assert rec.dropped == 2


def test_record_dir_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RECORD_DIR_ENV, raising=False)
    assert record_dir_from_env() is None
    monkeypatch.setenv(RECORD_DIR_ENV, "  ")
    assert record_dir_from_env() is None
    monkeypatch.setenv(RECORD_DIR_ENV, "data/sessions")
    assert record_dir_from_env() == Path("data/sessions")


def test_websocket_session_is_recorded_only_when_enabled(tmp_path: Path) -> None:
    frame = json.loads(FIXTURE.read_text())["frames"][0]["input"]
    out = tmp_path / "sessions"
    client = TestClient(create_app(web_dir=None, record_dir=out))
    with client.websocket_connect("/ws/landmarks") as ws:
        acks = 0
        for i in range(3):
            ws.send_text(json.dumps({**frame, "ts": 1000 + i * STEP}))
        while acks < 3:  # el görünür: ack'lerin arasında segment mesajı da gelir
            acks += ws.receive_json()["type"] == "ack"
    files = list(out.glob("*.npz"))
    assert len(files) == 1
    assert load_session(files[0]).ts.tolist() == [1000, 1033, 1066]

    # Varsayılan: kayıt kapalı, hiçbir dosya yazılmaz.
    off = tmp_path / "off"
    client = TestClient(create_app(web_dir=None))
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps({**frame, "ts": 1000}))
        ws.receive_json()
    assert not off.exists()


def test_resting_hands_hit_the_cap_without_motion_rule() -> None:
    clips, _ = replay(resting_hands_session(), SegmenterConfig())
    assert clips, "default config should still produce clips"
    # El hiç kadrajdan çıkmaz: klipler 4 s sınırında kesilir, sonuncusu kapanışta.
    reasons = [c.reason for c in clips]
    assert reasons[:-1] == ["max_duration"] * (len(clips) - 1)
    assert reasons[-1] == "flush"
    assert reasons.count("max_duration") >= 2


def test_motion_rule_finds_each_sign() -> None:
    session = resting_hands_session(signs=3)
    cfg = SegmenterConfig(min_hand_speed=0.35)
    clips, discards = replay(session, cfg)
    assert [c.reason for c in clips] == ["hands_down"] * 3
    assert discards == 0
    assert all(0.8 <= c.end_s - c.start_s <= 1.2 for c in clips)
    summary = evaluate([session], cfg, expected=3)
    assert summary["clips"] == 3
    assert summary["error"] == 0
    assert summary["forced"] == 0
    assert summary["reasons"] == {"hands_down": 3}


def test_default_grid_starts_with_current_default_and_has_no_duplicates() -> None:
    grid = default_grid()
    assert grid[0] == SegmenterConfig()
    assert len(set(grid)) == len(grid)
    assert any(c.min_hand_speed is not None for c in grid)


def test_cli_table_and_timeline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = resting_hands_session(signs=2)
    path = tmp_path / "s.npz"
    np.savez_compressed(path, ts=s.ts, landmarks=s.landmarks, mask=s.mask)
    assert main([str(path), "--expected", "2"]) == 0
    table = capsys.readouterr().out
    assert "| # | Config |" in table
    # En iyi satır hareket kuralı kullanan ve hatası 0 olan bir ayar olmalı.
    best = table.splitlines()[4]
    assert "min_hand_speed" in best and "| 0 |" in best
    assert main([str(path), "--timeline", "0"]) == 0
    assert "max_duration" in capsys.readouterr().out


def test_load_session_rejects_bad_shapes(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, ts=np.zeros(3, dtype=np.int64), landmarks=np.zeros((2, 55, 3)), mask=np.zeros((2, 55), bool))
    with pytest.raises(ValueError):
        load_session(path)


def _fail_write(*args: object, **kwargs: object) -> None:
    raise OSError("disk full")


def test_failed_save_leaves_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = SessionRecorder(tmp_path)
    rec.add(1, *hand_frame(0.0))
    monkeypatch.setattr(np, "savez_compressed", _fail_write)
    with pytest.raises(OSError):
        rec.save()
    assert list(tmp_path.iterdir()) == []


def test_websocket_close_survives_failed_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    frame = json.loads(FIXTURE.read_text())["frames"][0]["input"]
    monkeypatch.setattr(np, "savez_compressed", _fail_write)
    client = TestClient(create_app(web_dir=None, record_dir=tmp_path))
    with client.websocket_connect("/ws/landmarks") as ws:
        ws.send_text(json.dumps({**frame, "ts": 1000}))
        while ws.receive_json()["type"] != "ack":
            pass
    assert "Could not save session" in caplog.text
    assert list(tmp_path.iterdir()) == []
