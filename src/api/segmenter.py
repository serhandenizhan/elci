"""Canlı kare akışından tek işaretlik klipleri kesen durum makinesi.

İzole işaret modeli tek tek kare değil, bir işaretin baştan sona kare
dizisini ister. Bu modül her WebSocket bağlantısı için ayrı tutulur ve
normalize kareleri sırayla alır.

Kural (MVP, canlı testlerde ayarlanacak):
- Bir kare "aktif" sayılır: kare geçerlidir (iki omuz görünür) ve en az bir
  el tespit edilmiştir. max_wrist_y verilirse elin bileği (el noktası 0) bu
  değerden yukarıda olmalıdır (normalize y aşağı doğru artar; birim omuz
  genişliği). Böylece kucakta duran eller işaret sayılmaz.
- IDLE: art arda start_frames aktif kare gelince kayıt başlar; bu kareler
  klibe dahildir.
- RECORDING: her kare eklenir. Son aktif kareden sonra end_gap_ms boyunca
  aktif kare gelmezse işaret biter. Klip son aktif karede kesilir (sondaki
  boş kareler atılır). Süre max_duration_ms'i aşarsa işaret zorla biter.
  İki kare arasında end_gap_ms'ten uzun boşluk varsa (sekme arka planda,
  kamera takıldı) klip boşluktan önceki karede biter ("frame_gap"); yeni
  kare boşta gelmiş gibi işlenir. Boşluğun içi bilinmediği için birleştirilmez.
- Süresi min_duration_ms'ten kısa klip gürültü sayılır ve atılır.

Süreler istemcinin ts değerine (ms) göre ölçülür; kare hızından bağımsızdır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.preprocessing.schema import LEFT_HAND_SLICE, NUM_COORDS, NUM_LANDMARKS, RIGHT_HAND_SLICE


@dataclass(frozen=True)
class SegmenterConfig:
    start_frames: int = 2
    end_gap_ms: int = 300
    min_duration_ms: int = 250
    max_duration_ms: int = 4000
    max_frames: int = 240
    max_wrist_y: float | None = None

    def __post_init__(self) -> None:
        if self.start_frames < 1:
            raise ValueError("start_frames must be >= 1")
        if not 0 <= self.min_duration_ms < self.max_duration_ms:
            raise ValueError("need 0 <= min_duration_ms < max_duration_ms")
        if self.end_gap_ms <= 0:
            raise ValueError("end_gap_ms must be > 0")
        if self.max_frames < self.start_frames:
            raise ValueError("max_frames must be >= start_frames")


@dataclass(frozen=True)
class Clip:
    """Tek işaretlik klip: normalize (T, 55, 3) dizi ve (T, 55) maske."""

    landmarks: np.ndarray
    mask: np.ndarray
    ts_start: int
    ts_end: int

    @property
    def num_frames(self) -> int:
        return int(self.landmarks.shape[0])

    @property
    def duration_ms(self) -> int:
        return self.ts_end - self.ts_start


@dataclass(frozen=True)
class SegmentEvent:
    """Durum değişikliği. kind: "start", "end" (clip dolu) veya "discard"."""

    kind: str
    ts: int
    clip: Clip | None = None
    reason: str | None = None


@dataclass
class _Buffer:
    ts: list[int] = field(default_factory=list)
    landmarks: list[np.ndarray] = field(default_factory=list)
    mask: list[np.ndarray] = field(default_factory=list)
    active: list[bool] = field(default_factory=list)

    def clear(self) -> None:
        self.ts.clear()
        self.landmarks.clear()
        self.mask.clear()
        self.active.clear()

    def append(self, ts: int, landmarks: np.ndarray, mask: np.ndarray, active: bool) -> None:
        self.ts.append(ts)
        self.landmarks.append(landmarks)
        self.mask.append(mask)
        self.active.append(active)


class SignSegmenter:
    """Bağlantı başına bir örnek tutulur; push() her kare için çağrılır."""

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self._recording = False
        self._streak: _Buffer = _Buffer()  # IDLE iken art arda aktif kareler
        self._clip: _Buffer = _Buffer()  # RECORDING iken klip kareleri
        self._last_active_ts = -1
        self._last_ts = -1

    @property
    def recording(self) -> bool:
        return self._recording

    def reset(self) -> None:
        self._recording = False
        self._streak.clear()
        self._clip.clear()
        self._last_active_ts = -1

    def is_active(self, landmarks: np.ndarray, mask: np.ndarray) -> bool:
        """Kare işaret yapılıyor gibi mi (geçerli kare + görünür, kalkık el)."""
        if not mask.any():
            # Normalizasyon geçersiz kareyi tamamen maskeler (omuz yok).
            return False
        for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
            if not mask[sl].any():
                continue
            wrist_y = landmarks[sl.start, 1]
            if self.config.max_wrist_y is None or wrist_y < self.config.max_wrist_y:
                return True
        return False

    def push(self, ts: int, landmarks: np.ndarray, mask: np.ndarray) -> list[SegmentEvent]:
        """Normalize bir kareyi işler, oluşan olayları döner (çoğu karede boş)."""
        landmarks = np.asarray(landmarks, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if landmarks.shape != (NUM_LANDMARKS, NUM_COORDS) or mask.shape != (NUM_LANDMARKS,):
            raise ValueError("expected (55, 3) landmarks and (55,) mask")
        if ts <= self._last_ts:
            # Geriye giden zaman damgası (istemci saati) akışı bozar; kare yok sayılır.
            return []
        self._last_ts = ts

        active = self.is_active(landmarks, mask)
        cfg = self.config
        events: list[SegmentEvent] = []

        if not self._recording:
            return self._push_idle(ts, landmarks, mask, active)

        # Uzun kare boşluğu: klip boşluktan önce biter, bu kare boştaymış gibi işlenir.
        if ts - self._clip.ts[-1] >= cfg.end_gap_ms:
            events.append(self._finish(self._clip.ts[-1], reason="frame_gap"))
            events.extend(self._push_idle(ts, landmarks, mask, active))
            return events

        if active:
            self._last_active_ts = ts
        self._clip.append(ts, landmarks, mask, active)

        if not active and ts - self._last_active_ts >= cfg.end_gap_ms:
            events.append(self._finish(ts, reason="hands_down"))
            return events
        events.extend(self._check_max(ts))
        return events

    def _push_idle(
        self, ts: int, landmarks: np.ndarray, mask: np.ndarray, active: bool
    ) -> list[SegmentEvent]:
        cfg = self.config
        events: list[SegmentEvent] = []
        if not active:
            self._streak.clear()
            return events
        # Uzun boşluk sonrası gelen aktif kare eski seriyle birleştirilmez.
        if self._streak.ts and ts - self._streak.ts[-1] >= cfg.end_gap_ms:
            self._streak.clear()
        self._streak.append(ts, landmarks, mask, True)
        if len(self._streak.ts) < cfg.start_frames:
            return events
        self._recording = True
        self._clip = self._streak
        self._streak = _Buffer()
        self._last_active_ts = ts
        events.append(SegmentEvent("start", ts=self._clip.ts[0]))
        # Başlangıç kareleri tek başına süre sınırını aşamaz; yine de kontrol edilir.
        events.extend(self._check_max(ts))
        return events

    def flush(self) -> list[SegmentEvent]:
        """Bağlantı kapanırken ya da senaryo değişirken yarım klibi bitirir."""
        if not self._recording:
            self._streak.clear()
            return []
        return [self._finish(self._clip.ts[-1], reason="flush")]

    def _check_max(self, ts: int) -> list[SegmentEvent]:
        if ts - self._clip.ts[0] >= self.config.max_duration_ms:
            return [self._finish(ts, reason="max_duration")]
        if len(self._clip.ts) >= self.config.max_frames:
            return [self._finish(ts, reason="max_frames")]
        return []

    def _finish(self, ts: int, reason: str) -> SegmentEvent:
        buf = self._clip
        # Sondaki aktif olmayan kareler klibe girmez.
        last = max(i for i, a in enumerate(buf.active) if a)
        clip = Clip(
            landmarks=np.stack(buf.landmarks[: last + 1]),
            mask=np.stack(buf.mask[: last + 1]),
            ts_start=buf.ts[0],
            ts_end=buf.ts[last],
        )
        self.reset()
        if clip.duration_ms < self.config.min_duration_ms:
            return SegmentEvent("discard", ts=ts, reason="too_short")
        return SegmentEvent("end", ts=ts, clip=clip, reason=reason)
