"""Canlı kameradaki bozulmaların taklidi (normalize landmark klipleri üzerinde).

Aynı işlemler hem eğitim artırmasında (dataset.augment_clip) hem de eğitim
raporundaki bozulmuş test ölçümünde (run_training) kullanılır. Koordinatlar
normalize uzaydadır: orijin omuz ortası, birim omuz genişliği, y aşağı doğru.

Buradaki değerler varsayımdır: gerçek kameradaki dağılım ölçülmedi.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.preprocessing.schema import (
    LEFT_HAND_SLICE,
    LEFT_SHOULDER,
    POSE_NAMES,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
)

HAND_SLICES = (LEFT_HAND_SLICE, RIGHT_HAND_SLICE)

def _mirror_order() -> np.ndarray:
    """Aynalamada her noktanın yerine geçecek noktanın indeksi (sol <-> sağ)."""
    order = np.arange(RIGHT_HAND_SLICE.stop)
    for i, name in enumerate(POSE_NAMES):
        # POSE_NAMES içinde hem "left_*" hem "*_left" (mouth_left) biçimi var.
        if name.startswith("left_"):
            partner = "right_" + name[len("left_") :]
        elif name.endswith("_left"):
            partner = name[: -len("_left")] + "_right"
        else:
            continue
        j = POSE_NAMES.index(partner)
        order[[i, j]] = order[[j, i]]
    order[LEFT_HAND_SLICE] = np.arange(RIGHT_HAND_SLICE.start, RIGHT_HAND_SLICE.stop)
    order[RIGHT_HAND_SLICE] = np.arange(LEFT_HAND_SLICE.start, LEFT_HAND_SLICE.stop)
    return order


MIRROR_ORDER = _mirror_order()


def mirror_clip(landmarks: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Öbür elle yapılan işaretin taklidi: x işareti döner, sol ve sağ yer değiştirir."""
    lm = landmarks[:, MIRROR_ORDER].astype(np.float32, copy=True)
    mk = mask[:, MIRROR_ORDER].copy()
    lm[..., 0] *= -1.0
    lm[~mk] = 0.0
    return lm, mk


# Boşta duran el: omuz hizasının bu kadar altında ve neredeyse hareketsiz.
IDLE_HAND_MIN_Y = 1.0
IDLE_HAND_MAX_SPREAD = 0.3

# Bozulmuş test ölçümünde kullanılan sabit değerler.
EVAL_BOTTOM = 1.2  # bel civarı
EVAL_HALF_WIDTH = 1.4  # dar kadraj
EVAL_NOISE_STD = 0.25
EVAL_FRAMES = 22  # canlı denemede ölçülen ortanca klip uzunluğu


def resample_clip(
    landmarks: np.ndarray, mask: np.ndarray, target_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Klibi zaman ekseninde düzgün (en yakın kare) yeniden örnekler.

    Ara değer üretilmez; böylece maske ile koordinatlar tutarlı kalır.
    """
    if target_len < 1:
        raise ValueError("target_len must be >= 1")
    t = landmarks.shape[0]
    if t == target_len:
        return landmarks, mask
    # Kare merkezleri üzerinden en yakın indeks.
    idx = np.floor((np.arange(target_len) + 0.5) * t / target_len).astype(np.int64)
    idx = np.clip(idx, 0, t - 1)
    return landmarks[idx], mask[idx]


def _hand_centers(landmarks: np.ndarray, mask: np.ndarray, sl: slice) -> tuple[np.ndarray, np.ndarray]:
    """Kare başına elin (x, y) merkezi ve elin görüldüğü kareler."""
    mk = mask[:, sl]
    count = mk.sum(axis=1)
    total = np.where(mk[:, :, None], landmarks[:, sl, :2], 0.0).sum(axis=1)
    return total / np.maximum(count, 1)[:, None], count > 0


def find_idle_hand(landmarks: np.ndarray, mask: np.ndarray) -> slice | None:
    """Diğer el işaret yaparken aşağıda hareketsiz duran elin dilimi.

    Tek el görünüyorsa ya da iki el de aynı durumdaysa None döner; böylece
    iki elli işaretler ve tek elli klipler bozulmaz.
    """
    idle, active = [], []
    for sl in HAND_SLICES:
        centers, present = _hand_centers(landmarks, mask, sl)
        if not present.any():
            continue
        seen = centers[present]
        spread = float(np.sqrt(seen.var(axis=0).sum()))
        resting = float(np.median(seen[:, 1])) > IDLE_HAND_MIN_Y and spread < IDLE_HAND_MAX_SPREAD
        (idle if resting else active).append(sl)
    return idle[0] if len(idle) == 1 and len(active) == 1 else None


def drop_idle_hand(landmarks: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boşta duran el kadraj dışındaymış gibi maskelenir."""
    sl = find_idle_hand(landmarks, mask)
    if sl is None:
        return landmarks, mask
    lm, mk = landmarks.copy(), mask.copy()
    mk[:, sl] = False
    lm[:, sl] = 0.0
    return lm, mk


def crop_to_frame(
    landmarks: np.ndarray,
    mask: np.ndarray,
    bottom: float,
    half_width: float,
    rng: np.random.Generator,
    masked: bool,
    noise_std: float = EVAL_NOISE_STD,
) -> tuple[np.ndarray, np.ndarray]:
    """Alt kenarı y=bottom, yan kenarları |x|=half_width olan dar kadraj.

    Merkezi dışarıda kalan el o karede tamamen kaybolur (el modeli bulamaz).
    Dışarıda kalan poz noktaları için iki durum vardır: masked=True ise nokta
    maskelenir; masked=False ise canlıdaki gibi nokta gelmeye devam eder ama
    tahmindir (nokta başına sabit kayma ve kare başına küçük titreme).
    Omuzlar normalizasyon referansı olduğu için değiştirilmez.
    """
    lm, mk = landmarks.astype(np.float32, copy=True), mask.copy()
    outside = mk & ((lm[..., 1] > bottom) | (np.abs(lm[..., 0]) > half_width))

    for sl in HAND_SLICES:
        centers, present = _hand_centers(lm, mk, sl)
        gone = present & ((centers[:, 1] > bottom) | (np.abs(centers[:, 0]) > half_width))
        mk[gone, sl] = False

    pose_out = outside[:, POSE_SLICE].copy()
    pose_out[:, [LEFT_SHOULDER, RIGHT_SHOULDER]] = False
    frames, points = np.nonzero(pose_out)
    if masked:
        mk[frames, points] = False
    elif noise_std > 0 and frames.size:
        num_pose = pose_out.shape[1]
        offset = rng.normal(0.0, noise_std, (num_pose, 2))
        jitter = rng.normal(0.0, noise_std / 3.0, (frames.size, 2))
        lm[frames, points, :2] += (offset[points] + jitter).astype(np.float32)

    lm[~mk] = 0.0
    return lm, mk


def _cropped(masked: bool) -> Callable:
    def apply(lm, mk, rng):
        return crop_to_frame(lm, mk, EVAL_BOTTOM, EVAL_HALF_WIDTH, rng, masked=masked)

    return apply


def _live_like(lm, mk, rng):
    lm, mk = drop_idle_hand(lm, mk)
    lm, mk = _cropped(masked=False)(lm, mk, rng)
    return resample_clip(lm, mk, min(lm.shape[0], EVAL_FRAMES))


# Eğitim raporunda ayrılmış klipler bu bozulmalarla yeniden ölçülür.
DISTORTIONS: dict[str, Callable] = {
    "idle_hand_removed": lambda lm, mk, rng: drop_idle_hand(lm, mk),
    "cropped_masked": _cropped(masked=True),
    "cropped_noisy": _cropped(masked=False),
    "frames_22": lambda lm, mk, rng: resample_clip(lm, mk, min(lm.shape[0], EVAL_FRAMES)),
    "live_like": _live_like,
}


def distort_clips(clips, name: str, seed: int) -> tuple[list, int]:
    """Bütün kliplere tek bozulmayı uygular; (klipler, değişen klip sayısı).

    Sonuç (seed, sıra) ile belirlenir: iki mimari ve iki koşu aynı girdiyi görür.
    """
    apply = DISTORTIONS[name]
    out, changed = [], 0
    for i, (lm, mk) in enumerate(clips):
        new_lm, new_mk = apply(lm, mk, np.random.default_rng([seed, i]))
        changed += not (np.array_equal(new_lm, lm) and np.array_equal(new_mk, mk))
        out.append((new_lm, new_mk))
    return out, int(changed)
