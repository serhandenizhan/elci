"""Kare bazlı landmark normalizasyonu.

Bu dosya normalizasyonun Python referans uygulamasıdır. Tarayıcı (JS) tarafı
aynı adımları aynı sırayla, float64 (JS Number) ile uygulamalıdır. Bütün
işlemler IEEE 754 temel işlemleridir (+, -, *, /, sqrt); bu yüzden iki taraf
bit düzeyinde aynı sonucu üretir. Math.hypot gibi fonksiyonlar kullanılmaz.

Adımlar (bir kare, 55 nokta, maske ile, aspect_ratio = H / W):

0. Maskede olan değerlerden biri sonlu değilse (NaN, Inf) ValueError.
1. Sol veya sağ omuz maskede yoksa kare geçersizdir: çıktı tamamen 0.0,
   maske tamamen False.
2. Izotropik ölçekleme: her noktada  y_s = y * aspect_ratio.
   MediaPipe x'i genişliğe, y'yi yüksekliğe göre normalize eder; bu adım
   x, y ve z'yi aynı genişlik birimine getirir (kırpma yok). Böylece 1:1
   (AUTSL) ve 16:9 (web kamerası) kaynaklar aynı şekli üretir.
3. Merkez:  cx = (lx + rx) * 0.5,  cy = (ly_s + ry_s) * 0.5
4. Ölçek:   dx = rx - lx,  dy = ry_s - ly_s,  s = sqrt(dx * dx + dy * dy)
5. s < MIN_SHOULDER_WIDTH ise kare geçersizdir (adım 1 ile aynı çıktı).
6. Maskede olan her nokta için:
       x' = (x - cx) / s
       y' = (y_s - cy) / s
       z' = z / s
   z merkezlenmez; el ve poz z değerleri farklı referanslara göredir,
   yalnızca ölçek birliği sağlanır.
7. Maskede olmayan noktalar 0.0 olarak kalır. Çıktı maskesi girdi maskesidir.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .schema import (
    DEFAULT_ASPECT_RATIO,
    LEFT_SHOULDER,
    NUM_COORDS,
    NUM_LANDMARKS,
    RIGHT_SHOULDER,
    FrameArrays,
    payload_to_arrays,
)

# Güvenli epsilon: normalize görüntü koordinatlarında omuz genişliği bundan
# küçükse (pratikte poz hatası) kare geçersiz sayılır. Bölme sıfıra yaklaşmaz.
MIN_SHOULDER_WIDTH = 1e-6


def normalize_landmarks(
    landmarks: np.ndarray,
    mask: np.ndarray,
    aspect_ratio: float = DEFAULT_ASPECT_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek kareyi normalize eder.

    landmarks: (55, 3), mask: (55,) bool, aspect_ratio: H / W.
    Dönüş: (normalize (55, 3) float64, çıktı maskesi (55,) bool).
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    mk = np.asarray(mask, dtype=bool)
    if lm.shape != (NUM_LANDMARKS, NUM_COORDS) or mk.shape != (NUM_LANDMARKS,):
        raise ValueError(f"expected ({NUM_LANDMARKS}, {NUM_COORDS}) landmarks and ({NUM_LANDMARKS},) mask")
    out, out_mask = normalize_sequence(lm[None], mk[None], aspect_ratio)
    return out[0], out_mask[0]


def normalize_sequence(
    landmarks: np.ndarray,
    mask: np.ndarray,
    aspect_ratio: float | np.ndarray = DEFAULT_ASPECT_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Kare dizisini vektörel olarak normalize eder.

    landmarks: (T, 55, 3), mask: (T, 55) bool. aspect_ratio: tek sayı ya da
    (T,) dizisi (H / W). Her kare bağımsız işlenir; sonuç normalize_landmarks
    ile kare kare işlemeyle birebir aynıdır.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    mk = np.asarray(mask, dtype=bool)
    if lm.ndim != 3 or lm.shape[1:] != (NUM_LANDMARKS, NUM_COORDS) or mk.shape != lm.shape[:2]:
        raise ValueError(f"expected (T, {NUM_LANDMARKS}, {NUM_COORDS}) landmarks and (T, {NUM_LANDMARKS}) mask")

    # Maskeli değerler sonlu olmalı; maskesiz değerler zaten yok sayılır.
    if not np.all(np.isfinite(lm[mk])):
        raise ValueError("masked landmarks must be finite")

    aspect = np.broadcast_to(np.asarray(aspect_ratio, dtype=np.float64), (lm.shape[0],))
    if not (np.all(np.isfinite(aspect)) and np.all(aspect > 0)):
        raise ValueError("aspect_ratio must be positive and finite")

    # Maskesiz noktalar (NaN olabilir) hesaba girmesin diye sıfırlanır.
    lm = np.where(mk[:, :, None], lm, 0.0)

    # Adım 2: izotropik ölçekleme (y -> y * H / W).
    ys = lm[:, :, 1] * aspect[:, None]

    left_x = lm[:, LEFT_SHOULDER, 0]
    right_x = lm[:, RIGHT_SHOULDER, 0]
    left_y = ys[:, LEFT_SHOULDER]
    right_y = ys[:, RIGHT_SHOULDER]

    # Merkez ve ölçek: belgedeki sırayla, ara değerler float64.
    cx = (left_x + right_x) * 0.5
    cy = (left_y + right_y) * 0.5
    dx = right_x - left_x
    dy = right_y - left_y
    scale = np.sqrt(dx * dx + dy * dy)

    valid = mk[:, LEFT_SHOULDER] & mk[:, RIGHT_SHOULDER] & (scale >= MIN_SHOULDER_WIDTH)
    # Geçersiz karelerde sıfıra bölmeyi önlemek için geçici ölçek 1.0.
    safe_scale = np.where(valid, scale, 1.0)

    out = np.empty_like(lm)
    out[:, :, 0] = (lm[:, :, 0] - cx[:, None]) / safe_scale[:, None]
    out[:, :, 1] = (ys - cy[:, None]) / safe_scale[:, None]
    out[:, :, 2] = lm[:, :, 2] / safe_scale[:, None]

    out_mask = mk & valid[:, None]
    out[~out_mask] = 0.0
    return out, out_mask


def normalize_frame(payload: Mapping[str, Any]) -> FrameArrays:
    """WebSocket yükünü doğrular, diziye çevirir ve normalize eder."""
    frame = payload_to_arrays(payload)
    out, out_mask = normalize_landmarks(frame.landmarks, frame.mask, frame.aspect_ratio)
    return FrameArrays(
        ts=frame.ts, landmarks=out, mask=out_mask, aspect_ratio=frame.aspect_ratio
    )
