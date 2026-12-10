"""SignSegmenter testleri: kare akışından tek işaretlik klip kesme."""

from __future__ import annotations

import numpy as np
import pytest

from src.api.segmenter import SegmenterConfig, SignSegmenter
from src.preprocessing.schema import (
    LEFT_HAND_SLICE,
    LEFT_SHOULDER,
    NUM_LANDMARKS,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
)

STEP = 33  # ~30 fps


def frame(hand: bool, wrist_y: float = 0.5, valid: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Normalize edilmiş sahte kare: geçerli poz, isteğe bağlı sağ el."""
    lm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    mask = np.zeros(NUM_LANDMARKS, dtype=bool)
    if not valid:
        return lm, mask
    mask[POSE_SLICE] = True
    lm[LEFT_SHOULDER] = [0.5, 0.0, 0.0]
    lm[RIGHT_SHOULDER] = [-0.5, 0.0, 0.0]
    if hand:
        mask[RIGHT_HAND_SLICE] = True
        lm[RIGHT_HAND_SLICE, 1] = wrist_y
    return lm, mask


def run(seg: SignSegmenter, pattern: list[bool], t0: int = 1000):
    """True/False dizisini kare akışı olarak verir; (ts, olaylar) listesi döner."""
    out = []
    for i, active in enumerate(pattern):
        ts = t0 + i * STEP
        out.append((ts, seg.push(ts, *frame(active))))
    return out


def kinds(results) -> list[str]:
    return [e.kind for _, evs in results for e in evs]


def ends(results):
    return [e for _, evs in results for e in evs if e.kind == "end"]


def test_single_sign_is_cut_at_last_active_frame() -> None:
    seg = SignSegmenter()
    res = run(seg, [False] * 3 + [True] * 20 + [False] * 15)
    assert kinds(res) == ["start", "end"]
    (end,) = ends(res)
    clip = end.clip
    assert clip.num_frames == 20
    assert clip.ts_start == 1000 + 3 * STEP
    assert clip.ts_end == 1000 + 22 * STEP
    assert clip.landmarks.shape == (20, 55, 3)
    assert clip.mask.shape == (20, 55)
    assert end.reason == "hands_down"
    assert not seg.recording


def test_start_needs_consecutive_active_frames() -> None:
    seg = SignSegmenter(SegmenterConfig(start_frames=3))
    res = run(seg, [True, True, False, True, False, True, True])
    assert kinds(res) == []
    assert not seg.recording
    res = run(seg, [True], t0=1000 + 7 * 33)
    assert kinds(res) == ["start"]
    assert seg.recording


def test_short_gap_does_not_split_a_sign() -> None:
    # 5 kare (~165 ms) boşluk end_gap_ms=300'den kısa: tek işaret.
    seg = SignSegmenter()
    res = run(seg, [True] * 10 + [False] * 5 + [True] * 10 + [False] * 12)
    assert kinds(res) == ["start", "end"]
    assert ends(res)[0].clip.num_frames == 25


def test_too_short_clip_is_discarded() -> None:
    seg = SignSegmenter(SegmenterConfig(min_duration_ms=250))
    res = run(seg, [True] * 4 + [False] * 12)  # ~100 ms
    assert kinds(res) == ["start", "discard"]
    assert [e.reason for _, evs in res for e in evs if e.kind == "discard"] == ["too_short"]


def test_max_duration_forces_end_and_restarts() -> None:
    seg = SignSegmenter(SegmenterConfig(max_duration_ms=1000))
    res = run(seg, [True] * 50)
    assert kinds(res)[:3] == ["start", "end", "start"]
    first = ends(res)[0]
    assert first.reason == "max_duration"
    assert first.clip.duration_ms >= 1000


def test_invalid_frames_are_inactive() -> None:
    seg = SignSegmenter()
    lm, mask = frame(True, valid=False)
    assert not seg.is_active(lm, mask)
    assert seg.is_active(*frame(True))
    assert not seg.is_active(*frame(False))


def test_max_wrist_y_ignores_resting_hands() -> None:
    seg = SignSegmenter(SegmenterConfig(max_wrist_y=1.2))
    assert seg.is_active(*frame(True, wrist_y=0.8))
    assert not seg.is_active(*frame(True, wrist_y=1.5))


def test_left_hand_counts_too() -> None:
    seg = SignSegmenter()
    lm, mask = frame(False)
    mask[LEFT_HAND_SLICE] = True
    assert seg.is_active(lm, mask)


def test_non_increasing_timestamps_are_ignored() -> None:
    seg = SignSegmenter()
    assert seg.push(1000, *frame(True)) == []
    assert seg.push(1000, *frame(True)) == []  # aynı ts: yok sayılır
    assert seg.push(900, *frame(True)) == []
    assert [e.kind for e in seg.push(1033, *frame(True))] == ["start"]


def test_flush_and_reset() -> None:
    seg = SignSegmenter()
    run(seg, [True] * 15)
    assert seg.recording
    events = seg.flush()
    assert [e.kind for e in events] == ["end"]
    assert events[0].reason == "flush"
    assert not seg.recording
    run(seg, [True] * 5, t0=5000)
    seg.reset()
    assert not seg.recording
    assert seg.flush() == []


def test_bad_shapes_raise() -> None:
    seg = SignSegmenter()
    with pytest.raises(ValueError):
        seg.push(1, np.zeros((10, 3)), np.zeros(10, dtype=bool))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_frames": 0},
        {"end_gap_ms": 0},
        {"min_duration_ms": 500, "max_duration_ms": 400},
        {"start_frames": 3, "max_frames": 2},
    ],
)
def test_invalid_config(kwargs) -> None:
    with pytest.raises(ValueError):
        SegmenterConfig(**kwargs)


def test_max_frames_cuts_clip_even_with_dense_timestamps() -> None:
    # 1 ms arayla gelen kareler max_duration_ms'i aşmasa bile max_frames ile kesilmeli.
    seg = SignSegmenter(SegmenterConfig(start_frames=2, min_duration_ms=0, max_duration_ms=4000, max_frames=5))
    events = []
    for i in range(5):
        events.extend(seg.push(1000 + i, *frame(True)))
    assert [e.kind for e in events] == ["start", "end"]
    assert events[-1].reason == "max_frames"
    assert events[-1].clip is not None
    assert events[-1].clip.num_frames == 5
    assert not seg.recording


def test_idle_streak_resets_after_long_time_gap() -> None:
    # Aralarında end_gap_ms'ten uzun boşluk olan iki aktif kare tek klip başlatmamalı.
    seg = SignSegmenter(SegmenterConfig(start_frames=2, end_gap_ms=300))
    assert seg.push(1000, *frame(True)) == []
    assert seg.push(11000, *frame(True)) == []
    assert not seg.recording
    events = seg.push(11033, *frame(True))
    assert [e.kind for e in events] == ["start"]
    assert events[0].ts == 11000


def test_long_frame_gap_while_recording_ends_clip_before_gap() -> None:
    # Ölçümde görüldü: 5.4 s kare gelmedi, sonraki kareler eski klibe eklendi.
    seg = SignSegmenter(SegmenterConfig(start_frames=2, end_gap_ms=300, min_duration_ms=100))
    events = []
    for i in range(10):
        events.extend(seg.push(1000 + i * STEP, *frame(True)))
    last_before_gap = 1000 + 9 * STEP
    assert seg.recording
    gap_events = seg.push(last_before_gap + 5400, *frame(True))
    assert [e.kind for e in gap_events] == ["end"]
    (end,) = gap_events
    assert end.reason == "frame_gap"
    assert end.clip.ts_end == last_before_gap
    assert end.clip.num_frames == 10
    # Boşluktan sonraki kare yeni bir serinin ilk karesidir.
    assert not seg.recording
    started = seg.push(last_before_gap + 5400 + STEP, *frame(True))
    assert [e.kind for e in started] == ["start"]
    assert started[0].ts == last_before_gap + 5400


def test_frame_gap_with_inactive_frame_ends_clip_and_stays_idle() -> None:
    seg = SignSegmenter(SegmenterConfig(start_frames=2, end_gap_ms=300, min_duration_ms=100))
    for i in range(10):
        seg.push(1000 + i * STEP, *frame(True))
    events = seg.push(1000 + 9 * STEP + 1000, *frame(False))
    assert [(e.kind, e.reason) for e in events] == [("end", "frame_gap")]
    assert not seg.recording


def test_short_clip_before_frame_gap_is_discarded() -> None:
    seg = SignSegmenter(SegmenterConfig(start_frames=2, end_gap_ms=300, min_duration_ms=250))
    seg.push(1000, *frame(True))
    seg.push(1033, *frame(True))
    assert seg.recording
    events = seg.push(5000, *frame(True))
    assert [(e.kind, e.reason) for e in events] == [("discard", "too_short")]


def test_normal_frame_spacing_does_not_trigger_frame_gap() -> None:
    # 30 fps'teki takılmalar (ör. 120 ms) klibi bölmemeli.
    seg = SignSegmenter(SegmenterConfig(start_frames=2, end_gap_ms=300))
    ts, events = 1000, []
    for i in range(30):
        ts += 120 if i % 5 == 0 else STEP
        events.extend(seg.push(ts, *frame(True)))
    assert [e.kind for e in events] == ["start"]
    assert seg.recording
