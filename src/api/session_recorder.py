"""Canlı oturumu yerel diske kaydetme (yalnızca geliştirme ve ayar için).

Segmenter ayarlarını gerçek işaretlemeyle seçmek için bir bağlantının
normalize karelerini .npz dosyasına yazar; dosyalar
src/api/segment_replay.py ile farklı ayarlarla yeniden oynatılır.

Varsayılan olarak KAPALIDIR. ELCI_RECORD_DIR ortam değişkeni (ya da
create_app(record_dir=...)) verilirse açılır. Kayıtlar kişinin vücut
landmark'larını içerir: yalnızca kendi makinende, gitignore altındaki data/
içinde tut (ör. data/sessions). Repoya girmez (.npz gitignore'da ve CI
kontrolünde); dağıtımda (deploy) asla açılmaz. Görüntü kaydedilmez.

Dosya içeriği:
    ts         (T,)       int64, istemci zaman damgası (ms)
    landmarks  (T, 55, 3) float32, normalize
    mask       (T, 55)    bool
    kind       "normalized" (0 boyutlu metin)
"""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

import numpy as np

from src.preprocessing.schema import NUM_COORDS, NUM_LANDMARKS

RECORD_DIR_ENV = "ELCI_RECORD_DIR"
# 30 fps'te yaklaşık 30 dakika; bellek sınırsız büyümesin.
MAX_FRAMES = 54000


def record_dir_from_env() -> Path | None:
    value = os.environ.get(RECORD_DIR_ENV, "").strip()
    return Path(value) if value else None


class SessionRecorder:
    """Bir bağlantının karelerini bellekte toplar; save() ile diske yazar."""

    def __init__(self, out_dir: Path, max_frames: int = MAX_FRAMES) -> None:
        self.out_dir = Path(out_dir)
        self.max_frames = max_frames
        self._ts: list[int] = []
        self._landmarks: list[np.ndarray] = []
        self._mask: list[np.ndarray] = []
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._ts)

    def add(self, ts: int, landmarks: np.ndarray, mask: np.ndarray) -> None:
        if len(self._ts) >= self.max_frames:
            self.dropped += 1
            return
        self._ts.append(int(ts))
        self._landmarks.append(np.asarray(landmarks, dtype=np.float32).copy())
        self._mask.append(np.asarray(mask, dtype=bool).copy())

    def save(self) -> Path | None:
        """Kareleri atomik olarak yazar; boş oturumda dosya oluşturmaz."""
        if not self._ts:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.out_dir / f"session-{stamp}-{secrets.token_hex(3)}.npz"
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "wb") as fh:
                np.savez_compressed(
                    fh,
                    ts=np.asarray(self._ts, dtype=np.int64),
                    landmarks=np.stack(self._landmarks).reshape(-1, NUM_LANDMARKS, NUM_COORDS),
                    mask=np.stack(self._mask).reshape(-1, NUM_LANDMARKS),
                    kind=np.asarray("normalized"),
                )
            os.replace(tmp, path)
        finally:
            # Yazma yarıda kalırsa geçici dosya diskte bırakılmaz (başarıda zaten yoktur).
            tmp.unlink(missing_ok=True)
        return path
