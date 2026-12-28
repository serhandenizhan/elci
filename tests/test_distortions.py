"""Canlı kamera bozulmaları testleri (sentetik veri)."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.distortions import (
    DISTORTIONS,
    crop_to_frame,
    distort_clips,
    drop_idle_hand,
    find_idle_hand,
)
from src.preprocessing.schema import LEFT_HAND_SLICE, POSE_NAMES, RIGHT_HAND_SLICE

HIP = POSE_NAMES.index("left_hip")
SHOULDER = POSE_NAMES.index("left_shoulder")


def signing_clip(t: int = 40):
    """Sağ el göğüste hareket eder, sol el aşağıda durur, kalçalar aşağıdadır."""
    lm = np.zeros((t, 55, 3), dtype=np.float32)
    lm[:, SHOULDER, 0] = 0.5
    lm[:, HIP] = (0.3, 1.5, 0.0)
    lm[:, LEFT_HAND_SLICE] = (0.8, 1.8, 0.0)
    lm[:, RIGHT_HAND_SLICE] = (-0.4, 0.5, 0.0)
    lm[:, RIGHT_HAND_SLICE, 0] += np.linspace(-0.6, 0.6, t)[:, None].astype(np.float32)
    return lm, np.ones((t, 55), dtype=bool)


def test_only_the_resting_hand_is_dropped() -> None:
    lm, mk = signing_clip()
    assert find_idle_hand(lm, mk) == LEFT_HAND_SLICE
    out, out_mask = drop_idle_hand(lm, mk)
    assert not out_mask[:, LEFT_HAND_SLICE].any() and not out[:, LEFT_HAND_SLICE].any()
    assert out_mask[:, RIGHT_HAND_SLICE].all()
    assert mk.all()  # girdi değişmez


@pytest.mark.parametrize("y", [0.5, 1.8])
def test_two_hands_in_the_same_state_are_kept(y: float) -> None:
    lm, mk = signing_clip()
    lm[:, RIGHT_HAND_SLICE] = (-0.8, y, 0.0)
    lm[:, LEFT_HAND_SLICE] = (0.8, y, 0.0)
    assert find_idle_hand(lm, mk) is None


def test_a_single_visible_hand_is_never_dropped() -> None:
    lm, mk = signing_clip()
    mk[:, RIGHT_HAND_SLICE] = False
    assert find_idle_hand(lm, mk) is None


@pytest.mark.parametrize("masked", [True, False])
def test_crop_loses_the_low_hand_and_the_hips(masked: bool) -> None:
    lm, mk = signing_clip()
    out, out_mask = crop_to_frame(lm, mk, 1.2, 1.4, np.random.default_rng(0), masked=masked)
    assert not out_mask[:, LEFT_HAND_SLICE].any()
    assert out_mask[:, RIGHT_HAND_SLICE].all()
    assert out_mask[:, SHOULDER].all()
    np.testing.assert_array_equal(out[:, SHOULDER], lm[:, SHOULDER])
    if masked:
        assert not out_mask[:, HIP].any() and not out[:, HIP].any()
    else:
        assert out_mask[:, HIP].all()
        assert not np.allclose(out[:, HIP, :2], lm[:, HIP, :2])


def test_distortions_are_repeatable_and_keep_masked_points_zero() -> None:
    clips = [signing_clip(), signing_clip(30)]
    for name in DISTORTIONS:
        first, changed = distort_clips(clips, name, seed=3)
        again, _ = distort_clips(clips, name, seed=3)
        assert changed == 2, name
        for (a, am), (b, bm) in zip(first, again):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(am, bm)
            assert not a[~am].any()
    assert len(distort_clips(clips, "frames_22", seed=3)[0][0][0]) == 22


def test_live_augmentation_presets_change_clips_and_defaults_do_not_use_them() -> None:
    pytest.importorskip("torch")
    from src.models.dataset import LIVE_AUGMENT, AugmentConfig, augment_clip

    lm, mk = signing_clip(80)
    off = {"scale_range": 0.0, "rotation_deg": 0.0, "speed_range": 0.0, "min_crop_ratio": 1.0,
           "joint_drop_prob": 0.0, "frame_drop_prob": 0.0}
    same, same_mask = augment_clip(lm, mk, AugmentConfig(**off), np.random.default_rng(0))
    np.testing.assert_array_equal(same, lm)
    np.testing.assert_array_equal(same_mask, mk)

    cfg = AugmentConfig(**off, **{name: 1.0 for name in LIVE_AUGMENT})
    lengths = set()
    for seed in range(20):
        out, out_mask = augment_clip(lm, mk, cfg, np.random.default_rng(seed))
        assert not out_mask[:, LEFT_HAND_SLICE].any()
        assert not out[~out_mask].any()
        assert 12 <= len(out) <= 80
        lengths.add(len(out))
    assert len(lengths) > 1


@pytest.mark.parametrize(
    "bad",
    [{"crop_prob": 1.5}, {"crop_bottom_range": (2.0, 1.0)}, {"low_fps_max_step": 0.5}, {"crop_noise_std": -1.0}],
)
def test_live_augmentation_bounds(bad: dict) -> None:
    pytest.importorskip("torch")
    from src.models.dataset import AugmentConfig

    with pytest.raises(ValueError):
        AugmentConfig(**bad)


def test_mirror_clip_swaps_sides_and_negates_x():
    """Sol el sağa geçer, tüm sol/sağ poz çiftleri (ağız köşeleri dahil) yer değiştirir, x işareti döner."""
    from src.models.distortions import mirror_clip
    from src.preprocessing import schema

    lm = np.random.default_rng(0).normal(size=(3, 55, 3)).astype(np.float32)
    mk = np.ones((3, 55), dtype=bool)
    mk[:, schema.LEFT_HAND_SLICE] = False
    lm[~mk] = 0.0
    out, out_mk = mirror_clip(lm, mk)

    assert not out_mk[:, schema.RIGHT_HAND_SLICE].any()
    assert out_mk[:, schema.LEFT_HAND_SLICE].all()
    np.testing.assert_allclose(out[:, schema.LEFT_HAND_SLICE, 0], -lm[:, schema.RIGHT_HAND_SLICE, 0])
    np.testing.assert_allclose(out[:, schema.LEFT_HAND_SLICE, 1:], lm[:, schema.RIGHT_HAND_SLICE, 1:])

    # Ağız köşeleri dahil POSE_NAMES içindeki tüm sol/sağ çiftleri yer değiştirmeli.
    mouth_left = schema.POSE_NAMES.index("mouth_left")
    mouth_right = schema.POSE_NAMES.index("mouth_right")
    np.testing.assert_allclose(out[:, mouth_left, 0], -lm[:, mouth_right, 0])
    np.testing.assert_allclose(out[:, mouth_left, 1:], lm[:, mouth_right, 1:])
    np.testing.assert_allclose(out[:, mouth_right, 0], -lm[:, mouth_left, 0])
    np.testing.assert_allclose(out[:, mouth_right, 1:], lm[:, mouth_left, 1:])

    pairs_checked = 0
    for i, name in enumerate(schema.POSE_NAMES):
        if "left" in name:
            partner = name.replace("left", "right")
            j = schema.POSE_NAMES.index(partner)
            np.testing.assert_allclose(out[:, i, 0], -lm[:, j, 0])
            np.testing.assert_allclose(out[:, i, 1:], lm[:, j, 1:])
            np.testing.assert_allclose(out[:, j, 0], -lm[:, i, 0])
            np.testing.assert_allclose(out[:, j, 1:], lm[:, i, 1:])
            pairs_checked += 1
        elif "right" not in name:
            # Merkez noktalar (ör. burun) kendi indeksinde kalır, yalnızca x işareti döner.
            np.testing.assert_allclose(out[:, i, 0], -lm[:, i, 0])
            np.testing.assert_allclose(out[:, i, 1:], lm[:, i, 1:])
    assert pairs_checked == 6

    back, back_mk = mirror_clip(out, out_mk)
    np.testing.assert_array_equal(back, lm)
    np.testing.assert_array_equal(back_mk, mk)


def test_mirror_augment_is_off_by_default():
    """Varsayılan ayar aynalama yapmaz; ön ayar açar."""
    pytest.importorskip("torch")
    from src.models.dataset import MIRROR_AUGMENT, AugmentConfig

    assert AugmentConfig().mirror_prob == 0.0
    assert AugmentConfig(**MIRROR_AUGMENT).mirror_prob == 0.5


def test_mirror_prob_in_augment_clip() -> None:
    """augment_clip mirror_prob=1.0 iken klibi aynalar, 0.0 iken değiştirmez."""
    pytest.importorskip("torch")
    from src.models.dataset import AugmentConfig, augment_clip
    from src.models.distortions import mirror_clip

    lm, mk = signing_clip(16)
    off = {
        "scale_range": 0.0,
        "rotation_deg": 0.0,
        "speed_range": 0.0,
        "min_crop_ratio": 1.0,
        "joint_drop_prob": 0.0,
        "frame_drop_prob": 0.0,
    }
    same, same_mk = augment_clip(lm, mk, AugmentConfig(**off, mirror_prob=0.0), np.random.default_rng(0))
    np.testing.assert_array_equal(same, lm)
    np.testing.assert_array_equal(same_mk, mk)

    mirrored, mirrored_mk = augment_clip(lm, mk, AugmentConfig(**off, mirror_prob=1.0), np.random.default_rng(0))
    expected, expected_mk = mirror_clip(lm, mk)
    np.testing.assert_array_equal(mirrored, expected)
    np.testing.assert_array_equal(mirrored_mk, expected_mk)

    with pytest.raises(ValueError):
        AugmentConfig(mirror_prob=1.5)
