"""MVP landmark sözleşmesi (landmark contract).

Bu modül Python (çevrimdışı) ve tarayıcı (canlı) tarafının paylaştığı tek
landmark düzenini tanımlar. Kare başına düzen 55 noktadır:

    [0:13]   üst gövde poz noktaları (POSE_INDICES sırasıyla)
    [13:34]  sol el, 21 nokta (MediaPipe HandLandmarker sırası)
    [34:55]  sağ el, 21 nokta (MediaPipe HandLandmarker sırası)

Her nokta [x, y, z] üçlüsüdür. x ve y MediaPipe'ın görüntüye göre
normalize koordinatlarıdır (0..1), z MediaPipe'ın verdiği derinliktir.

"Sol" ve "sağ" her zaman işaretçinin anatomik sol ve sağ eli/omzu demektir.

Kanonik yön (x ekseni): AYNALANMAMIŞ görünüm. Kameraya bakan işaretçinin
anatomik sol omzu görüntünün sağ tarafında olur, yani
left_shoulder.x > right_shoulder.x. Tarayıcı MediaPipe'a HAM kareyi verir;
yalnızca ekrandaki önizleme CSS ile aynalanır. Aynalanmış (selfie) kaynak
varsa çıkarım öncesinde yatay çevrilerek kanonik hale getirilir.

WebSocket JSON yükü (kare başına):

    {"ts": <int ms>, "pose": [...], "left_hand": [...], "right_hand": [...],
     "aspect_ratio": <float, isteğe bağlı>}

- "aspect_ratio": görüntü yüksekliği / genişliği (H / W), pozitif sonlu
  sayı, varsayılan 1.0. MediaPipe x'i genişliğe, y'yi yüksekliğe göre 0..1
  normalize eder; normalizasyon y'yi bu oranla çarparak x, y ve z'yi aynı
  genişlik birimine getirir (kırpma yok, izotropik ölçekleme).

- "pose": 13 noktalık alt küme (POSE_INDICES sırası). Kolaylık için 33
  noktalık tam MediaPipe pozu da kabul edilir ve alt kümeye indirgenir.
  Tarayıcı tarafı 13 nokta göndermelidir.
- "left_hand" / "right_hand": 21 nokta.
- Tespit edilemeyen grup için null veya boş liste [] gönderilir.
- Bilinmeyen anahtar kabul edilmez (sözleşme bilinçli olarak katıdır).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

# MediaPipe PoseLandmarker çıktısındaki toplam nokta sayısı.
MEDIAPIPE_POSE_COUNT = 33

# Sabitlenmiş 13 üst gövde poz noktası (MediaPipe PoseLandmarker indeksleri).
# Baş referansı: burun, iki kulak, iki ağız köşesi (ağız yakınındaki
# işaretler için konum bilgisi verir). Gövde: omuz, dirsek, bilek, kalça.
POSE_INDICES: tuple[int, ...] = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24)
POSE_NAMES: tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)

NUM_POSE = len(POSE_INDICES)
NUM_HAND = 21
NUM_COORDS = 3
NUM_LANDMARKS = NUM_POSE + 2 * NUM_HAND  # 55

POSE_SLICE = slice(0, NUM_POSE)
LEFT_HAND_SLICE = slice(NUM_POSE, NUM_POSE + NUM_HAND)
RIGHT_HAND_SLICE = slice(NUM_POSE + NUM_HAND, NUM_LANDMARKS)

# Birleşik 55'lik dizideki omuz konumları (normalizasyon referansı).
LEFT_SHOULDER = POSE_NAMES.index("left_shoulder")
RIGHT_SHOULDER = POSE_NAMES.index("right_shoulder")

# Sözleşme sürümü: düzen, normalizasyon veya yük alanları değişirse artırılır.
# Çevrimdışı .npz dosyalarına yazılır; eski çıkarımlar böylece ayırt edilir.
CONTRACT_VERSION = "1"

PAYLOAD_KEYS = frozenset({"ts", "pose", "left_hand", "right_hand"})
OPTIONAL_PAYLOAD_KEYS = frozenset({"aspect_ratio"})
DEFAULT_ASPECT_RATIO = 1.0

assert len(POSE_NAMES) == NUM_POSE


class PayloadError(ValueError):
    """Yük sözleşmeye uymadığında fırlatılır."""


@dataclass(frozen=True)
class FrameArrays:
    """Tek karenin dizi hali.

    landmarks: (55, 3) float64; eksik noktalar 0.0.
    mask: (55,) bool; nokta tespit edildiyse True.
    aspect_ratio: görüntü yüksekliği / genişliği (H / W).
    """

    ts: int
    landmarks: np.ndarray
    mask: np.ndarray
    aspect_ratio: float = DEFAULT_ASPECT_RATIO


def _is_number(value: Any) -> bool:
    # bool, int'in alt sınıfı olduğu için ayrıca dışlanır.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _is_valid_ts(ts: Any) -> bool:
    return not isinstance(ts, bool) and isinstance(ts, int) and ts >= 0


def _is_valid_aspect_ratio(value: Any) -> bool:
    return _is_number(value) and value > 0


def _validate_points(name: str, points: Any, allowed_counts: tuple[int, ...]) -> bool:
    """Bir nokta grubunu doğrular. Grup varsa True, yoksa (null/[]) False döner."""
    if points is None:
        return False
    if not isinstance(points, (list, tuple)):
        raise PayloadError(f"'{name}' must be a list or null")
    if len(points) == 0:
        return False
    if len(points) not in allowed_counts:
        raise PayloadError(
            f"'{name}' must have {' or '.join(map(str, allowed_counts))} points, got {len(points)}"
        )
    for i, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != NUM_COORDS:
            raise PayloadError(f"'{name}[{i}]' must be [x, y, z]")
        if not all(_is_number(c) for c in point):
            raise PayloadError(f"'{name}[{i}]' must contain finite numbers")
    return True


def validate_payload(payload: Any) -> None:
    """Yükü sözleşmeye göre doğrular; uymazsa PayloadError fırlatır."""
    if not isinstance(payload, Mapping):
        raise PayloadError("payload must be a JSON object")
    keys = set(payload.keys())
    missing = PAYLOAD_KEYS - keys
    if missing:
        raise PayloadError(f"missing keys: {sorted(missing)}")
    extra = keys - PAYLOAD_KEYS - OPTIONAL_PAYLOAD_KEYS
    if extra:
        raise PayloadError(f"unknown keys: {sorted(extra)}")
    if not _is_valid_ts(payload["ts"]):
        raise PayloadError("'ts' must be a non-negative integer (ms)")
    if "aspect_ratio" in payload and not _is_valid_aspect_ratio(payload["aspect_ratio"]):
        raise PayloadError("'aspect_ratio' must be a positive finite number (height / width)")
    _validate_points("pose", payload["pose"], (NUM_POSE, MEDIAPIPE_POSE_COUNT))
    _validate_points("left_hand", payload["left_hand"], (NUM_HAND,))
    _validate_points("right_hand", payload["right_hand"], (NUM_HAND,))


def select_pose_subset(full_pose: Sequence[Sequence[float]]) -> list[list[float]]:
    """33 noktalık MediaPipe pozundan sabit 13 noktalık alt kümeyi seçer."""
    if len(full_pose) != MEDIAPIPE_POSE_COUNT:
        raise PayloadError(f"full pose must have {MEDIAPIPE_POSE_COUNT} points")
    return [list(full_pose[i]) for i in POSE_INDICES]


def payload_to_arrays(payload: Mapping[str, Any]) -> FrameArrays:
    """Doğrulanmış yükü (55, 3) diziye ve (55,) maskeye dönüştürür."""
    validate_payload(payload)
    landmarks = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float64)
    mask = np.zeros(NUM_LANDMARKS, dtype=bool)

    pose = payload["pose"]
    if pose:
        if len(pose) == MEDIAPIPE_POSE_COUNT:
            pose = select_pose_subset(pose)
        landmarks[POSE_SLICE] = np.asarray(pose, dtype=np.float64)
        mask[POSE_SLICE] = True

    for key, sl in (("left_hand", LEFT_HAND_SLICE), ("right_hand", RIGHT_HAND_SLICE)):
        points = payload[key]
        if points:
            landmarks[sl] = np.asarray(points, dtype=np.float64)
            mask[sl] = True

    aspect_ratio = float(payload.get("aspect_ratio", DEFAULT_ASPECT_RATIO))
    return FrameArrays(
        ts=int(payload["ts"]), landmarks=landmarks, mask=mask, aspect_ratio=aspect_ratio
    )


def build_payload(
    ts: int,
    pose: Sequence[Sequence[float]] | None,
    left_hand: Sequence[Sequence[float]] | None,
    right_hand: Sequence[Sequence[float]] | None,
    aspect_ratio: float | None = None,
) -> dict[str, Any]:
    """Nokta gruplarından sözleşmeye uygun yük üretir ve doğrular.

    aspect_ratio verilirse (H / W) yüke eklenir; verilmezse alan yazılmaz.
    """
    if not _is_valid_ts(ts):
        raise PayloadError("'ts' must be a non-negative integer (ms)")

    def _as_list(points: Sequence[Sequence[float]] | None) -> list[list[float]] | None:
        if points is None or len(points) == 0:
            return None
        return [[float(c) for c in p] for p in points]

    pose_list = _as_list(pose)
    if pose_list is not None and len(pose_list) == MEDIAPIPE_POSE_COUNT:
        pose_list = select_pose_subset(pose_list)
    payload: dict[str, Any] = {
        "ts": ts,
        "pose": pose_list,
        "left_hand": _as_list(left_hand),
        "right_hand": _as_list(right_hand),
    }
    if aspect_ratio is not None:
        payload["aspect_ratio"] = aspect_ratio
    validate_payload(payload)
    return payload
