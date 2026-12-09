"""landmark_sample.json fixture dosyasını yeniden üretir.

Ham kareler sabit seed ile üretilen sentetik değerlerdir (gerçek veri değil).
Beklenen çıktı Python referans normalizasyonu ile hesaplanır. Tarayıcı JS
tarafı aynı ham kareleri kendi normalizasyonundan geçirip "expected"
alanıyla karşılaştırmalıdır.

Kullanım (repo kökünden):
    python -m tests.fixtures.generate_landmark_sample
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.preprocessing.normalize import MIN_SHOULDER_WIDTH, normalize_frame
from src.preprocessing.schema import (
    LEFT_SHOULDER,
    MEDIAPIPE_POSE_COUNT,
    NUM_HAND,
    NUM_POSE,
    POSE_INDICES,
    POSE_NAMES,
    RIGHT_SHOULDER,
)

FIXTURE_PATH = Path(__file__).with_name("landmark_sample.json")
SEED = 20261209


def _points(rng: np.random.Generator, n: int, cx: float, cy: float, spread: float) -> list[list[float]]:
    # Okunabilirlik için 4 ondalığa yuvarlanmış sentetik noktalar.
    xy = rng.normal(loc=(cx, cy), scale=spread, size=(n, 2))
    z = rng.normal(loc=0.0, scale=0.05, size=(n, 1))
    pts = np.round(np.concatenate([xy, z], axis=1), 4)
    return pts.tolist()


def _pose13(rng: np.random.Generator) -> list[list[float]]:
    pose = _points(rng, NUM_POSE, 0.5, 0.5, 0.08)
    # Omuzları gerçekçi konuma sabitle (normalizasyon referansı).
    pose[LEFT_SHOULDER][:2] = [0.6123, 0.5531]
    pose[RIGHT_SHOULDER][:2] = [0.3877, 0.5469]
    return pose


def build_frames() -> list[dict]:
    rng = np.random.default_rng(SEED)
    frames = []

    frames.append({
        "name": "full_frame",
        "input": {
            "ts": 0,
            "pose": _pose13(rng),
            "left_hand": _points(rng, NUM_HAND, 0.68, 0.40, 0.03),
            "right_hand": _points(rng, NUM_HAND, 0.32, 0.42, 0.03),
        },
    })

    frames.append({
        "name": "missing_left_hand",
        "input": {
            "ts": 33,
            "pose": _pose13(rng),
            "left_hand": None,
            "right_hand": _points(rng, NUM_HAND, 0.35, 0.38, 0.03),
        },
    })

    frames.append({
        "name": "no_pose",
        "input": {
            "ts": 67,
            "pose": None,
            "left_hand": _points(rng, NUM_HAND, 0.66, 0.45, 0.03),
            "right_hand": [],
        },
    })

    # 33 noktalık tam poz: alt kümenin doğru seçildiğini sınar.
    full_pose = _points(rng, MEDIAPIPE_POSE_COUNT, 0.5, 0.5, 0.1)
    full_pose[POSE_INDICES[LEFT_SHOULDER]][:2] = [0.6001, 0.5602]
    full_pose[POSE_INDICES[RIGHT_SHOULDER]][:2] = [0.4012, 0.5398]
    frames.append({
        "name": "full_pose_33",
        "input": {
            "ts": 100,
            "pose": full_pose,
            "left_hand": _points(rng, NUM_HAND, 0.70, 0.35, 0.03),
            "right_hand": None,
        },
    })

    # Omuzlar üst üste: ölçek epsilon altında, kare geçersiz.
    degenerate = _pose13(rng)
    degenerate[RIGHT_SHOULDER] = list(degenerate[LEFT_SHOULDER])
    frames.append({
        "name": "degenerate_shoulders",
        "input": {
            "ts": 133,
            "pose": degenerate,
            "left_hand": _points(rng, NUM_HAND, 0.68, 0.40, 0.03),
            "right_hand": None,
        },
    })

    # 16:9 web kamerası karesi: aspect_ratio = H / W = 9 / 16. y koordinatları
    # y * aspect_ratio ile ölçeklenir. Önceki karelerden sonra eklenir ki
    # rng akışı ve mevcut kareler değişmesin.
    wide = {
        "ts": 167,
        "pose": _pose13(rng),
        "left_hand": _points(rng, NUM_HAND, 0.68, 0.40, 0.03),
        "right_hand": _points(rng, NUM_HAND, 0.32, 0.42, 0.03),
        "aspect_ratio": 0.5625,
    }
    frames.append({"name": "wide_16x9", "input": wide})

    for frame in frames:
        out = normalize_frame(frame["input"])
        frame["expected"] = {
            "landmarks": out.landmarks.tolist(),
            "mask": out.mask.tolist(),
        }
    return frames


def build_fixture() -> dict:
    return {
        "description": (
            "Shared Python/JS landmark normalization fixture. Synthetic values, not real data. "
            "Layout: 13 pose points (pose_indices order), then 21 left hand, then 21 right hand. "
            "Canonical orientation: unmirrored view (left_shoulder.x > right_shoulder.x). "
            "Optional input field aspect_ratio = image height / width (default 1.0): y is multiplied "
            "by it before centering and scaling. "
            "Compare normalized output in float64; expected values are exact Python results."
        ),
        "pose_indices": list(POSE_INDICES),
        "pose_names": list(POSE_NAMES),
        "min_shoulder_width": MIN_SHOULDER_WIDTH,
        "recommended_tolerance": 1e-9,
        "frames": build_frames(),
    }


def main() -> None:
    FIXTURE_PATH.write_text(json.dumps(build_fixture(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
