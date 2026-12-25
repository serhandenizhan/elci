"""Eğitim kliplerini canlı segmenter kuralıyla kırpma.

Canlıda model, SignSegmenter'ın kestiği klibi görür; veri setindeki video ise
işaretten önce ve sonra bekleme kareleri içerir. Bu modül aynı durum
makinesini kayıtlı kare dizisine uygular. Numpy dışında bağımlılığı yoktur.

Kural:
- Segmenter tek klip üretirse o klip kullanılır.
- Birden fazla klip üretirse (işaret bölündüyse) multi="longest" en uzun
  parçayı (canlıda görülene en yakın), multi="span" ilk parçanın başından
  son parçanın sonuna kadarını alır.
- Hiç klip üretmezse tam klip korunur. Örnek atılmaz: zor örneklerin test
  setinden düşmesi doğruluğu olduğundan yüksek gösterir.
"""

from __future__ import annotations

import numpy as np

from src.api.segmenter import LIVE_CONFIG, SegmenterConfig, SignSegmenter

MULTI_POLICIES = ("longest", "span")


def trim_clip(
    landmarks: np.ndarray,
    mask: np.ndarray,
    timestamps_ms: np.ndarray,
    config: SegmenterConfig = LIVE_CONFIG,
    multi: str = "longest",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Normalize klibi kırpar. Dönüş: (landmarks, mask, segmenter klip sayısı)."""
    if multi not in MULTI_POLICIES:
        raise ValueError(f"multi must be one of {MULTI_POLICIES}, got {multi!r}")
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    if ts.shape != (landmarks.shape[0],):
        raise ValueError("timestamps_ms must have one value per frame")
    if ts.size > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("timestamps_ms must be strictly increasing")

    segmenter = SignSegmenter(config)
    events = []
    for t, frame, frame_mask in zip(ts, landmarks, mask):
        events.extend(segmenter.push(int(t), frame, frame_mask))
    events.extend(segmenter.flush())
    clips = [e.clip for e in events if e.kind == "end" and e.clip is not None]
    if not clips:
        return landmarks, mask, 0

    if multi == "span":
        start_ts, end_ts = clips[0].ts_start, clips[-1].ts_end
    else:
        best = max(clips, key=lambda c: (c.num_frames, -c.ts_start))
        start_ts, end_ts = best.ts_start, best.ts_end
    keep = (ts >= start_ts) & (ts <= end_ts)
    return landmarks[keep], mask[keep], len(clips)
