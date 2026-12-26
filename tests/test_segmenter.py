"""SignSegmenter testleri: kare akışından tek işaretlik klip kesme."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.api.segmenter import LIVE_CONFIG, SegmenterConfig, SignSegmenter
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


# --- Hareket kuralı (min_hand_speed) -------------------------------------------


def hand_at(x: float, y: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Sağ eli (x, y) noktasında olan geçerli kare."""
    lm, mask = frame(True, wrist_y=y)
    lm[RIGHT_HAND_SLICE, 0] = x
    return lm, mask


def motion_seg(**kw) -> SignSegmenter:
    cfg = dict(start_frames=2, end_gap_ms=300, min_hand_speed=0.3, motion_window_ms=200)
    cfg.update(kw)
    return SignSegmenter(SegmenterConfig(**cfg))


def test_still_visible_hand_never_starts_a_sign() -> None:
    # Ölçümde görüldü: kadrajda duran eller klibi 4 s sınırına kadar uzatıyordu.
    seg = motion_seg()
    events = []
    for i in range(150):
        events.extend(seg.push(1000 + i * STEP, *hand_at(0.2)))
    assert events == []
    assert not seg.recording


def test_moving_hand_starts_and_ends_when_hand_stops_in_view() -> None:
    seg = motion_seg()
    ts, events = 1000, []
    # 1 s hareket: kare başına 0.05 omuz genişliği (~1.5 / s).
    for i in range(30):
        ts += STEP
        events.extend(seg.push(ts, *hand_at(0.05 * i)))
    last_moving = ts
    # El kadrajda durur; işaret end_gap sonra bitmeli, 4 s beklemeden.
    for _ in range(30):
        ts += STEP
        events.extend(seg.push(ts, *hand_at(0.05 * 29)))
    assert [e.kind for e in events] == ["start", "end"]
    end = events[-1]
    assert end.reason == "hands_down"
    assert end.clip.duration_ms < 1100
    # Hız penceresi geriye baktığı için son aktif kare son hareketten biraz sonradır.
    assert last_moving <= end.clip.ts_end <= last_moving + 200


def test_motion_rule_respects_max_wrist_y() -> None:
    seg = motion_seg(max_wrist_y=1.0)
    events = []
    for i in range(30):
        events.extend(seg.push(1000 + i * STEP, *hand_at(0.05 * i, y=1.5)))
    assert events == []


def test_hand_speed_needs_half_a_window_of_history() -> None:
    seg = motion_seg()
    seg.push(1000, *hand_at(0.0))
    assert seg.hand_speed(RIGHT_HAND_SLICE.start) is None
    seg.push(1033, *hand_at(0.5))  # 33 ms: titreşim büyük hız gibi görünür
    assert seg.hand_speed(RIGHT_HAND_SLICE.start) is None
    seg.push(1100, *hand_at(0.1))
    speed = seg.hand_speed(RIGHT_HAND_SLICE.start)
    assert speed == pytest.approx(0.1 / 0.1)
    # El kaybolunca geçmiş silinir.
    seg.push(1133, *frame(False))
    assert seg.hand_speed(RIGHT_HAND_SLICE.start) is None


def test_motion_history_drops_after_long_gap() -> None:
    seg = motion_seg()
    for i in range(10):
        seg.push(1000 + i * STEP, *hand_at(0.05 * i))
    seg.push(5000, *hand_at(3.0))
    # Boşluktan önceki konum hız hesabına girmez (yoksa sahte büyük hız).
    assert seg.hand_speed(RIGHT_HAND_SLICE.start) is None


@pytest.mark.parametrize("kwargs", [{"min_hand_speed": 0.0}, {"min_hand_speed": -1.0}, {"motion_window_ms": 0}])
def test_invalid_motion_config(kwargs) -> None:
    with pytest.raises(ValueError):
        SegmenterConfig(**kwargs)


def test_keep_hand_speed_bridges_slow_phases_of_a_sign() -> None:
    # Hızlı başlangıç, yavaş orta kısım, hızlı bitiş: tek eşik böler, histerezis birleştirir.
    def run_pattern(cfg: SegmenterConfig):
        seg = SignSegmenter(cfg)
        ts, x, events = 1000, 0.0, []
        for step in [0.05] * 12 + [0.015] * 15 + [0.05] * 12 + [0.0] * 30:
            ts += STEP
            x += step
            events.extend(seg.push(ts, *hand_at(x)))
        return [e for e in events if e.kind == "end"]

    single = run_pattern(SegmenterConfig(start_frames=2, end_gap_ms=300, min_hand_speed=1.0))
    hyst = run_pattern(SegmenterConfig(start_frames=2, end_gap_ms=300, min_hand_speed=1.0, keep_hand_speed=0.3))
    assert len(single) == 2  # yavaş kısım (~0.45 / s) klibi böler
    assert len(hyst) == 1
    assert hyst[0].reason == "hands_down"
    assert hyst[0].clip.duration_ms > 1100


def test_keep_hand_speed_does_not_start_a_sign() -> None:
    # Düşük eşik yalnızca kayıt sürerken geçerlidir; yavaş hareket işaret başlatmaz.
    seg = SignSegmenter(SegmenterConfig(start_frames=2, min_hand_speed=1.0, keep_hand_speed=0.3))
    events, x = [], 0.0
    for i in range(60):
        x += 0.015  # ~0.45 / s
        events.extend(seg.push(1000 + i * STEP, *hand_at(x)))
    assert events == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"keep_hand_speed": 0.3},
        {"min_hand_speed": 0.5, "keep_hand_speed": 0.8},
        {"min_hand_speed": 0.5, "keep_hand_speed": 0.0},
    ],
)
def test_invalid_keep_hand_speed(kwargs) -> None:
    with pytest.raises(ValueError):
        SegmenterConfig(**kwargs)


# --- Ön kayıt (pre_roll_ms) ------------------------------------------------


def clips_of(events):
    return [e.clip for e in events if e.kind == "end"]


def test_pre_roll_prepends_frames_before_the_first_active_one() -> None:
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=100))
    res = run(seg, [False] * 10 + [True] * 20 + [False] * 15)
    (end,) = ends(res)
    first_active = 1000 + 10 * STEP
    # 100 ms içine 33 ms aralıklı 3 kare sığar.
    assert end.clip.ts_start == first_active - 3 * STEP
    assert end.clip.num_frames == 23
    assert end.clip.ts_end == 1000 + 29 * STEP
    # Baştaki kareler gerçekten elsiz kareler, sonrakiler elli.
    hands = end.clip.mask[:, RIGHT_HAND_SLICE].any(axis=1)
    assert hands.tolist() == [False] * 3 + [True] * 20
    # "start" olayı işaretin algılandığı kareyi gösterir.
    start = next(e for _, evs in res for e in evs if e.kind == "start")
    assert start.ts == first_active


def test_pre_roll_is_off_by_default_and_on_in_live_config() -> None:
    assert SegmenterConfig().pre_roll_ms == 0
    assert LIVE_CONFIG.pre_roll_ms == 300


def test_pre_roll_uses_what_is_available_at_stream_start() -> None:
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=500))
    (end,) = ends(run(seg, [False] * 2 + [True] * 20 + [False] * 15))
    assert end.clip.ts_start == 1000
    assert end.clip.num_frames == 22


def test_pre_roll_does_not_rescue_a_too_short_clip() -> None:
    # 5 aktif kare ~132 ms; ön kayıtla ~330 ms olur ama yine gürültüdür.
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=200))
    assert kinds(run(seg, [False] * 10 + [True] * 5 + [False] * 15)) == ["start", "discard"]


def test_pre_roll_includes_a_broken_start_streak() -> None:
    seg = SignSegmenter(SegmenterConfig(start_frames=3, pre_roll_ms=100))
    (end,) = ends(run(seg, [False] * 5 + [True, True, False] + [True] * 15 + [False] * 15))
    assert end.clip.ts_start == 1000 + 5 * STEP
    assert end.clip.num_frames == 18


def test_reset_clears_pre_roll() -> None:
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=150))
    run(seg, [False] * 10)
    seg.reset()
    (end,) = ends(run(seg, [True] * 20 + [False] * 15, t0=1000 + 10 * STEP))
    assert end.clip.ts_start == 1000 + 10 * STEP


def test_pre_roll_drops_after_long_frame_gap() -> None:
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=1000))
    run(seg, [False] * 10)
    t0 = 1000 + 9 * STEP + 400  # end_gap_ms=300'den uzun boşluk, 1000 ms pencerenin içinde
    (end,) = ends(run(seg, [True] * 20 + [False] * 15, t0=t0))
    assert end.clip.ts_start == t0


def test_next_sign_pre_roll_reuses_tail_but_never_the_previous_clip() -> None:
    # Boşluk 10 kare: ilk klip 300 ms sonra biter, ikinci işaret hemen başlar.
    seg = SignSegmenter(SegmenterConfig(pre_roll_ms=2000))
    first, second = ends(run(seg, [True] * 15 + [False] * 10 + [True] * 15 + [False] * 15))
    assert first.clip.ts_end == 1000 + 14 * STEP
    assert second.clip.ts_start == 1000 + 15 * STEP


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("motion", [False, True])
def test_pre_roll_only_extends_clip_starts(seed: int, motion: bool) -> None:
    """Rastgele akışta ön kayıt klip sayısını, sebepleri ve bitişleri değiştirmez."""
    rng = np.random.default_rng(seed)
    base = SegmenterConfig(
        max_duration_ms=1500, max_frames=40,
        min_hand_speed=1.0 if motion else None, keep_hand_speed=0.5 if motion else None,
    )
    ts, x, stream = 1000, 0.0, []
    while len(stream) < 400:
        state, speed = rng.choice(["none", "still", "move"]), rng.uniform(0.02, 0.1)
        for _ in range(int(rng.integers(1, 40))):
            ts += int(rng.integers(400, 900)) if rng.random() < 0.01 else int(rng.integers(20, 50))
            x += speed if state == "move" else 0.0
            stream.append((ts, *(frame(False) if state == "none" else hand_at(x))))

    def play(cfg):
        seg = SignSegmenter(cfg)
        return [e for f in stream for e in seg.push(*f)] + seg.flush()

    without, with_pre = play(base), play(replace(base, pre_roll_ms=300))
    assert [(e.kind, e.ts, e.reason) for e in without] == [(e.kind, e.ts, e.reason) for e in with_pre]
    assert clips_of(without)
    all_ts = [t for t, _, _ in stream]
    previous_end = -1
    for old, new in zip(clips_of(without), clips_of(with_pre)):
        assert new.ts_end == old.ts_end
        assert old.ts_start - 300 <= new.ts_start <= old.ts_start
        assert new.ts_start > previous_end
        previous_end = new.ts_end
        # Klip kaynak akışın kesintisiz bir parçasıdır.
        i, j = all_ts.index(new.ts_start), all_ts.index(new.ts_end)
        np.testing.assert_array_equal(new.landmarks, np.stack([f[1] for f in stream[i : j + 1]]))
        np.testing.assert_array_equal(new.landmarks[-old.num_frames :], old.landmarks)


def test_negative_pre_roll_is_rejected() -> None:
    with pytest.raises(ValueError, match="pre_roll_ms"):
        SegmenterConfig(pre_roll_ms=-1)


def test_live_config_keeps_a_sign_with_a_static_hold_in_one_clip() -> None:
    # Gerçek TİD videolarında görüldü: işaretin ortasında ~0.5 s sabit duruş.
    seg = SignSegmenter(LIVE_CONFIG)
    ts, x, events = 1000, 0.0, []
    for step in [0.06] * 12 + [0.0] * 16 + [0.06] * 12 + [0.0] * 30:
        ts += STEP
        x += step
        events.extend(seg.push(ts, *hand_at(x)))
    assert [e.kind for e in events] == ["start", "end"]
    assert events[-1].clip.duration_ms > 1100
