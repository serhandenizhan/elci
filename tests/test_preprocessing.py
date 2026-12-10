"""Landmark sözleşmesi, normalizasyon, bölme ve çıkarıcı yardımcıları testleri."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.extraction.mediapipe_extractor import (
    ExtractorConfig,
    MediaPipeExtractor,
    frame_timestamps,
    hand_result_to_points,
    payloads_to_arrays,
    pose_result_to_points,
)
from src.preprocessing.normalize import (
    MIN_SHOULDER_WIDTH,
    normalize_frame,
    normalize_landmarks,
    normalize_sequence,
)
from src.preprocessing.schema import (
    LEFT_HAND_SLICE,
    LEFT_SHOULDER,
    NUM_LANDMARKS,
    POSE_INDICES,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
    PayloadError,
    build_payload,
    payload_to_arrays,
    validate_payload,
)
from src.preprocessing.splits import (
    assert_signer_disjoint,
    split_samples_by_signer,
    split_signers,
)

FIXTURE = Path(__file__).parent / "fixtures" / "landmark_sample.json"


def _hand(x: float, y: float) -> list[list[float]]:
    return [[x, y, 0.0] for _ in range(21)]


def _pose(left=(0.6, 0.5), right=(0.4, 0.5)) -> list[list[float]]:
    pose = [[0.5, 0.5, 0.0] for _ in range(13)]
    pose[LEFT_SHOULDER] = [left[0], left[1], 0.0]
    pose[RIGHT_SHOULDER] = [right[0], right[1], 0.0]
    return pose


def _payload(**overrides):
    payload = {"ts": 0, "pose": _pose(), "left_hand": _hand(0.7, 0.3), "right_hand": _hand(0.3, 0.3)}
    payload.update(overrides)
    return payload


# --- Şema ---------------------------------------------------------------

def test_pose_contract_is_fixed():
    assert POSE_INDICES == (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24)
    assert NUM_LANDMARKS == 55
    assert POSE_INDICES[LEFT_SHOULDER] == 11 and POSE_INDICES[RIGHT_SHOULDER] == 12


def test_payload_to_arrays_layout_and_mask():
    frame = payload_to_arrays(_payload(left_hand=None))
    assert frame.landmarks.shape == (55, 3) and frame.landmarks.dtype == np.float64
    assert frame.mask[POSE_SLICE].all()
    assert not frame.mask[LEFT_HAND_SLICE].any()
    assert np.all(frame.landmarks[LEFT_HAND_SLICE] == 0.0)
    assert frame.mask[RIGHT_HAND_SLICE].all()
    assert frame.landmarks[RIGHT_HAND_SLICE][0, 0] == 0.3


def test_full_33_point_pose_is_reduced_to_subset():
    full = [[i / 100, i / 100, 0.0] for i in range(33)]
    frame = payload_to_arrays(_payload(pose=full))
    expected = np.asarray([full[i] for i in POSE_INDICES])
    np.testing.assert_array_equal(frame.landmarks[POSE_SLICE], expected)


@pytest.mark.parametrize(
    "bad",
    [
        {"ts": 0, "pose": None, "left_hand": None},  # eksik anahtar
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "face": []},  # bilinmeyen anahtar
        {"ts": -1, "pose": None, "left_hand": None, "right_hand": None},
        {"ts": True, "pose": None, "left_hand": None, "right_hand": None},
        {"ts": 1.5, "pose": None, "left_hand": None, "right_hand": None},
        {"ts": 0, "pose": [[0, 0, 0]] * 12, "left_hand": None, "right_hand": None},
        {"ts": 0, "pose": None, "left_hand": [[0, 0]] * 21, "right_hand": None},
        {"ts": 0, "pose": None, "left_hand": [[0, 0, float("nan")]] * 21, "right_hand": None},
        {"ts": 0, "pose": None, "left_hand": [[0, 0, "1"]] * 21, "right_hand": None},
        {"ts": 0, "pose": "x", "left_hand": None, "right_hand": None},
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "aspect_ratio": 0},
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "aspect_ratio": -1.0},
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "aspect_ratio": float("inf")},
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "aspect_ratio": True},
        {"ts": 0, "pose": None, "left_hand": None, "right_hand": None, "aspect_ratio": "1"},
        [],
    ],
)
def test_invalid_payloads_rejected(bad):
    with pytest.raises(PayloadError):
        validate_payload(bad)


def test_build_payload_roundtrip():
    payload = build_payload(5, _pose(), None, _hand(0.2, 0.2))
    validate_payload(payload)
    assert payload["left_hand"] is None
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize("ts", [True, 1.5, -1, "0", None])
def test_build_payload_rejects_bad_ts(ts):
    with pytest.raises(PayloadError):
        build_payload(ts, _pose(), None, None)


def test_build_payload_aspect_ratio_optional():
    assert "aspect_ratio" not in build_payload(0, _pose(), None, None)
    assert build_payload(0, _pose(), None, None, 0.5625)["aspect_ratio"] == 0.5625
    with pytest.raises(PayloadError):
        build_payload(0, _pose(), None, None, 0.0)


def test_canonical_orientation_is_unmirrored():
    frame = payload_to_arrays(_payload())
    assert frame.landmarks[LEFT_SHOULDER, 0] > frame.landmarks[RIGHT_SHOULDER, 0]


# --- Normalizasyon ------------------------------------------------------

def test_normalization_hand_computed_values():
    # Omuz orta noktası (0.5, 0.5), omuz genişliği 0.2.
    out = normalize_frame(_payload(left_hand=_hand(0.7, 0.3), right_hand=None))
    np.testing.assert_allclose(out.landmarks[LEFT_SHOULDER], [0.5, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.landmarks[RIGHT_SHOULDER], [-0.5, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.landmarks[LEFT_HAND_SLICE][0], [1.0, -1.0, 0.0], atol=1e-12)
    assert np.all(out.landmarks[RIGHT_HAND_SLICE] == 0.0)
    assert not out.mask[RIGHT_HAND_SLICE].any()


def test_normalization_is_translation_and_scale_invariant():
    base = payload_to_arrays(_payload())
    moved = base.landmarks.copy()
    moved[:, :2] = moved[:, :2] * 2.0 + np.array([0.1, -0.2])
    moved[:, 2] = moved[:, 2] * 2.0
    a, _ = normalize_landmarks(base.landmarks, base.mask)
    b, _ = normalize_landmarks(moved, base.mask)
    np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_masked_landmarks_raise(bad):
    frame = payload_to_arrays(_payload())
    broken = frame.landmarks.copy()
    broken[13 + 3, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        normalize_landmarks(broken, frame.mask)
    with pytest.raises(ValueError, match="finite"):
        normalize_sequence(broken[None], frame.mask[None])


def test_non_finite_unmasked_landmarks_are_ignored():
    frame = payload_to_arrays(_payload(left_hand=None))
    broken = frame.landmarks.copy()
    broken[LEFT_HAND_SLICE] = np.nan  # maskede yok, yok sayılmalı
    out, _ = normalize_landmarks(broken, frame.mask)
    ref, _ = normalize_landmarks(frame.landmarks, frame.mask)
    np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_aspect_ratio_raises(bad):
    frame = payload_to_arrays(_payload())
    with pytest.raises(ValueError, match="aspect_ratio"):
        normalize_landmarks(frame.landmarks, frame.mask, bad)


def test_aspect_ratio_makes_resolutions_equivalent():
    # Aynı sahne (genişlik biriminde dünya koordinatları) iki çözünürlükte:
    # 1:1 ve 16:9 normalizasyondan sonra aynı şekli vermeli.
    rng = np.random.default_rng(3)
    world = rng.uniform(0.2, 0.8, size=(55, 3))  # genişlik birimi, y/W
    world[LEFT_SHOULDER, :2] = [0.62, 0.45]
    world[RIGHT_SHOULDER, :2] = [0.38, 0.47]
    mask = np.ones(55, dtype=bool)

    def to_image(height_over_width):
        img = world.copy()
        img[:, 1] = world[:, 1] / height_over_width  # MediaPipe y = Y / H
        return img

    square, _ = normalize_landmarks(to_image(1.0), mask, 1.0)
    wide, _ = normalize_landmarks(to_image(9 / 16), mask, 9 / 16)
    np.testing.assert_allclose(square, wide, atol=1e-12)
    # Oran yok sayılırsa şekil bozulur (yaşanan hatanın kanıtı).
    skewed, _ = normalize_landmarks(to_image(9 / 16), mask, 1.0)
    assert not np.allclose(square, skewed, atol=1e-3)


def test_sequence_accepts_per_frame_aspect_ratio():
    frame = payload_to_arrays(_payload())
    lm = np.stack([frame.landmarks, frame.landmarks])
    mk = np.stack([frame.mask, frame.mask])
    seq, _ = normalize_sequence(lm, mk, np.array([1.0, 0.5625]))
    a, _ = normalize_landmarks(frame.landmarks, frame.mask, 1.0)
    b, _ = normalize_landmarks(frame.landmarks, frame.mask, 0.5625)
    np.testing.assert_array_equal(seq[0], a)
    np.testing.assert_array_equal(seq[1], b)


def test_missing_pose_gives_empty_frame():
    out = normalize_frame(_payload(pose=None))
    assert np.all(out.landmarks == 0.0) and not out.mask.any()


def test_degenerate_shoulders_give_empty_frame():
    tiny = MIN_SHOULDER_WIDTH / 10
    out = normalize_frame(_payload(pose=_pose(left=(0.5 + tiny, 0.5), right=(0.5, 0.5))))
    assert np.all(out.landmarks == 0.0) and not out.mask.any()
    assert np.all(np.isfinite(out.landmarks))


def test_sequence_matches_per_frame_exactly():
    data = json.loads(FIXTURE.read_text())
    frames = [payload_to_arrays(f["input"]) for f in data["frames"]]
    lm = np.stack([f.landmarks for f in frames])
    mk = np.stack([f.mask for f in frames])
    aspect = np.array([f.aspect_ratio for f in frames])
    seq, seq_mask = normalize_sequence(lm, mk, aspect)
    for i, f in enumerate(frames):
        single, single_mask = normalize_landmarks(f.landmarks, f.mask, f.aspect_ratio)
        np.testing.assert_array_equal(seq[i], single)
        np.testing.assert_array_equal(seq_mask[i], single_mask)


def test_normalize_shape_errors():
    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((54, 3)), np.zeros(54, dtype=bool))
    with pytest.raises(ValueError):
        normalize_sequence(np.zeros((2, 55, 3)), np.zeros((3, 55), dtype=bool))


# --- Ortak fixture (Python/JS tutarlılığı) ------------------------------

def test_fixture_matches_reference_exactly():
    data = json.loads(FIXTURE.read_text())
    assert data["pose_indices"] == list(POSE_INDICES)
    assert data["min_shoulder_width"] == MIN_SHOULDER_WIDTH
    names = [f["name"] for f in data["frames"]]
    assert names == ["full_frame", "missing_left_hand", "no_pose", "full_pose_33", "degenerate_shoulders", "wide_16x9"]
    for frame in data["frames"]:
        out = normalize_frame(frame["input"])
        expected = np.asarray(frame["expected"]["landmarks"], dtype=np.float64)
        # JSON float gidiş dönüşü kayıpsızdır; birebir eşitlik beklenir.
        np.testing.assert_array_equal(out.landmarks, expected, err_msg=frame["name"])
        np.testing.assert_array_equal(out.mask, np.asarray(frame["expected"]["mask"]), err_msg=frame["name"])


def test_fixture_is_up_to_date_with_generator():
    from tests.fixtures.generate_landmark_sample import build_fixture

    assert json.loads(json.dumps(build_fixture())) == json.loads(FIXTURE.read_text())


# --- Bölme --------------------------------------------------------------

def test_split_signers_disjoint_and_complete():
    signers = [f"s{i:02d}" for i in range(43)]
    splits = split_signers(signers, seed=42)
    sets = [set(splits[k]) for k in ("train", "val", "test")]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    assert set().union(*sets) == set(signers)
    assert all(len(s) > 0 for s in sets)


def test_split_is_deterministic_and_order_independent():
    signers = list(range(20))
    a = split_signers(signers, seed=7)
    b = split_signers(list(reversed(signers)), seed=7)
    assert a == b
    assert split_signers(signers, seed=8) != a


def test_split_samples_by_signer():
    rng = np.random.default_rng(0)
    sample_signers = rng.integers(0, 10, size=500).tolist()
    splits = split_samples_by_signer(sample_signers, ratios=(0.6, 0.2, 0.2), seed=1)
    assert_signer_disjoint(splits, sample_signers)
    all_idx = np.concatenate(list(splits.values()))
    assert sorted(all_idx.tolist()) == list(range(500))


def test_assert_signer_disjoint_detects_overlap():
    with pytest.raises(AssertionError):
        assert_signer_disjoint({"train": [0], "test": [1]}, ["a", "a"])


@pytest.mark.parametrize("ratios", [(0.5, 0.5), (0.5, 0.3, 0.3), (0.0, 0.5, 0.5), (-0.1, 0.6, 0.5)])
def test_split_rejects_bad_ratios(ratios):
    with pytest.raises(ValueError):
        split_signers(list(range(10)), ratios=ratios)


@pytest.mark.parametrize("ratios", [(float("nan"), 0.5, 0.5), (0.5, float("inf"), 0.5), (0.5, 0.25, float("nan"))])
def test_split_rejects_non_finite_ratios(ratios):
    with pytest.raises(ValueError, match="finite"):
        split_signers(list(range(10)), ratios=ratios)


def test_split_rejects_too_few_signers():
    with pytest.raises(ValueError):
        split_signers(["a", "b"])


# --- Çıkarıcı yardımcıları (model dosyası gerekmez) ----------------------

def _lm(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _hand_result(entries):
    return SimpleNamespace(
        hand_landmarks=[[_lm(x, 0.5)] * 21 for _, _, x in entries],
        handedness=[[SimpleNamespace(category_name=label, score=score)] for label, score, _ in entries],
    )


def test_hand_labels_map_directly_to_anatomical():
    # Kanonik (aynalanmamış) görüntüde MediaPipe Tasks doğrudan anatomik etiket verir.
    result = _hand_result([("Left", 0.9, 0.3), ("Right", 0.8, 0.7)])
    left, right = hand_result_to_points(result)
    assert left[0][0] == 0.3 and right[0][0] == 0.7


def test_duplicate_hand_label_keeps_highest_score():
    result = _hand_result([("Left", 0.6, 0.1), ("Left", 0.95, 0.2)])
    left, right = hand_result_to_points(result)
    assert left[0][0] == 0.2 and right is None


def test_hand_with_wrong_point_count_is_skipped():
    result = SimpleNamespace(
        hand_landmarks=[[_lm(0.1, 0.5)] * 20, [_lm(0.9, 0.5)] * 21],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.99)],
            [SimpleNamespace(category_name="Right", score=0.5)],
        ],
    )
    left, right = hand_result_to_points(result)
    assert left is None and right[0][0] == 0.9


def test_pose_result_to_points():
    assert pose_result_to_points(SimpleNamespace(pose_landmarks=[])) is None
    pose = [_lm(i / 100, 0.5, 0.1) for i in range(33)]
    points = pose_result_to_points(SimpleNamespace(pose_landmarks=[pose]))
    assert len(points) == 33 and points[11] == [0.11, 0.5, 0.1]


def test_frame_timestamps_strictly_increasing():
    ts = frame_timestamps(5, 30.0)
    assert ts == [0, 33, 67, 100, 133]
    assert frame_timestamps(3, 0.0) == [0, 33, 67]  # geçersiz fps -> varsayılan 30
    fast = frame_timestamps(4, 5000.0)
    assert all(b > a for a, b in zip(fast, fast[1:]))


def test_payloads_to_arrays_shapes():
    payloads = [_payload(ts=0), _payload(ts=33, left_hand=None)]
    payloads[1]["aspect_ratio"] = 0.5625
    ts, lm, mk, aspect = payloads_to_arrays(payloads)
    assert ts.tolist() == [0, 33] and lm.shape == (2, 55, 3) and mk.shape == (2, 55)
    assert aspect.tolist() == [1.0, 0.5625]
    assert not mk[1, LEFT_HAND_SLICE].any()


def test_extractor_requires_existing_model_files(tmp_path):
    config = ExtractorConfig(hand_model_path=tmp_path / "hand.task", pose_model_path=tmp_path / "pose.task")
    with pytest.raises(FileNotFoundError):
        MediaPipeExtractor(config)


def test_fixture_input_not_mutated_by_normalization():
    data = json.loads(FIXTURE.read_text())
    original = copy.deepcopy(data["frames"][0]["input"])
    normalize_frame(data["frames"][0]["input"])
    assert data["frames"][0]["input"] == original


# --- Çıkarıcı yaşam döngüsü (sahte landmarker'larla, model gerekmez) -----

class _FakeTask:
    instances: list = []

    def __init__(self, kind):
        self.kind = kind
        self.closed = False
        self.calls = 0
        self.timestamps: list = []
        self.images: list = []
        _FakeTask.instances.append(self)

    def detect_for_video(self, image, ts):
        self.calls += 1
        self.timestamps.append(ts)
        self.images.append(image.numpy_view().copy())
        if self.kind == "pose":
            pose = [_lm(0.5, 0.5)] * 33
            pose[11] = _lm(0.6, 0.5)
            pose[12] = _lm(0.4, 0.5)
            return SimpleNamespace(pose_landmarks=[pose])
        return SimpleNamespace(hand_landmarks=[], handedness=[])

    def close(self):
        self.closed = True


@pytest.fixture
def fake_tasks(monkeypatch, tmp_path):
    from mediapipe.tasks.python import vision

    _FakeTask.instances = []
    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", lambda opts: _FakeTask("hand"))
    monkeypatch.setattr(vision.PoseLandmarker, "create_from_options", lambda opts: _FakeTask("pose"))
    hand, pose = tmp_path / "hand.task", tmp_path / "pose.task"
    hand.write_bytes(b"x")
    pose.write_bytes(b"x")
    return hand, pose


def _write_video(path, width=64, height=36, frames=4):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (width, height))
    for i in range(frames):
        img = np.zeros((height, width, 3), np.uint8)
        img[:, : width // 2] = (0, 0, 255)  # sol yarı kırmızı (BGR); aynalama testi için
        writer.write(img)
    writer.release()


def test_extract_video_sets_aspect_ratio_and_isolates_state(fake_tasks, tmp_path):
    hand_path, pose_path = fake_tasks
    video = tmp_path / "v.avi"
    _write_video(video, 64, 36, 4)
    config = ExtractorConfig(hand_model_path=hand_path, pose_model_path=pose_path)
    with MediaPipeExtractor(config) as extractor:
        first = extractor.extract_video(video)
        second = extractor.extract_video(video)
    assert len(first) == len(second) == 4
    assert all(p["aspect_ratio"] == 36 / 64 for p in first)
    # İki çağrı: 2 el + 2 poz landmarker'ı, hepsi kapalı, zaman damgası baştan başlar.
    assert len(_FakeTask.instances) == 4
    assert all(t.closed for t in _FakeTask.instances)
    assert all(t.timestamps[0] == 0 for t in _FakeTask.instances)


def test_extract_video_requires_with_block(fake_tasks, tmp_path):
    hand_path, pose_path = fake_tasks
    extractor = MediaPipeExtractor(ExtractorConfig(hand_model_path=hand_path, pose_model_path=pose_path))
    with pytest.raises(RuntimeError):
        extractor.extract_video(tmp_path / "missing.avi")


@pytest.mark.parametrize("mirrored", [False, True])
def test_mirrored_input_is_flipped_before_inference(fake_tasks, tmp_path, mirrored):
    hand_path, pose_path = fake_tasks
    video = tmp_path / "v.avi"
    _write_video(video, 64, 36, 2)
    config = ExtractorConfig(hand_model_path=hand_path, pose_model_path=pose_path, input_is_mirrored=mirrored)
    with MediaPipeExtractor(config) as extractor:
        extractor.extract_video(video)
    pose_task = next(t for t in _FakeTask.instances if t.kind == "pose")
    img = pose_task.images[0]
    left_is_red = bool(img[18, 5, 0] > 128 and img[18, 58, 0] < 128)  # RGB, R kanalı
    assert left_is_red == (not mirrored)


def test_pose_init_failure_closes_hand_landmarker(monkeypatch, fake_tasks):
    from mediapipe.tasks.python import vision

    hand_path, pose_path = fake_tasks

    def boom(opts):
        raise RuntimeError("pose init failed")

    monkeypatch.setattr(vision.PoseLandmarker, "create_from_options", boom)
    with MediaPipeExtractor(ExtractorConfig(hand_model_path=hand_path, pose_model_path=pose_path)) as extractor:
        with pytest.raises(RuntimeError, match="pose init failed"):
            extractor._open_tasks()
    assert len(_FakeTask.instances) == 1 and _FakeTask.instances[0].closed
