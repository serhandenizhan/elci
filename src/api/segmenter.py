"""Canlı kare akışından tek işaretlik klipleri kesen durum makinesi.

İzole işaret modeli tek tek kare değil, bir işaretin baştan sona kare
dizisini ister. Bu modül her WebSocket bağlantısı için ayrı tutulur ve
normalize kareleri sırayla alır.

Kural (MVP, canlı testlerde ayarlanacak):
- Bir kare "aktif" sayılır: kare geçerlidir (iki omuz görünür) ve en az bir
  el tespit edilmiştir. max_wrist_y verilirse elin bileği (el noktası 0) bu
  değerden yukarıda olmalıdır (normalize y aşağı doğru artar; birim omuz
  genişliği). Böylece kucakta duran eller işaret sayılmaz.
  min_hand_speed verilirse el ayrıca hareket ediyor olmalıdır: elin
  merkezinin son motion_window_ms içindeki ortalama hızı (omuz genişliği /
  saniye) bu değerin üstünde olmalı. Böylece kadrajda duran eller işareti
  uzatmaz. Hız, pencerenin en az yarısı kadar geçmiş olmadan hesaplanmaz
  (kısa aralıkta titreşim büyük hız gibi görünür); el yeni göründüğünde ilk
  ~100 ms aktif sayılmaz.
  keep_hand_speed (histerezis): kayıt başladıktan sonra daha düşük bu eşik
  kullanılır. İşaretler kesik kesiktir (hızlı ve yavaş anlar); tek eşik
  yavaş anlarda klibi böler. Dinlenen el ~0.1-0.3 hızındadır.
- IDLE: art arda start_frames aktif kare gelince kayıt başlar; bu kareler
  klibe dahildir.
- RECORDING: her kare eklenir. Son aktif kareden sonra end_gap_ms boyunca
  aktif kare gelmezse işaret biter. Klip son aktif karede kesilir (sondaki
  boş kareler atılır). Süre max_duration_ms'i aşarsa işaret zorla biter.
  İki kare arasında end_gap_ms'ten uzun boşluk varsa (sekme arka planda,
  kamera takıldı) klip boşluktan önceki karede biter ("frame_gap"); yeni
  kare boşta gelmiş gibi işlenir. Boşluğun içi bilinmediği için birleştirilmez.
- Süresi min_duration_ms'ten kısa klip gürültü sayılır ve atılır.
- pre_roll_ms (ön kayıt): hareket kuralı işareti ~200-300 ms geç fark eder ve
  işaretin başı kesilir. Boşta gelen son kareler tamponda tutulur; kayıt
  başlayınca ilk aktif kareden önceki pre_roll_ms içindekiler klibin başına
  eklenir. Bütün sınırlar (min/max süre, max_frames) ilk aktif kareden
  ölçülür: ön kayıt hangi kliplerin çıkacağını değiştirmez, yalnızca
  başlarını uzatır. Bir kare iki klibe birden girmez.

Süreler istemcinin ts değerine (ms) göre ölçülür; kare hızından bağımsızdır.
"""

from __future__ import annotations

from collections import deque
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
    min_hand_speed: float | None = None
    keep_hand_speed: float | None = None
    motion_window_ms: int = 200
    pre_roll_ms: int = 0

    def __post_init__(self) -> None:
        if self.start_frames < 1:
            raise ValueError("start_frames must be >= 1")
        if not 0 <= self.min_duration_ms < self.max_duration_ms:
            raise ValueError("need 0 <= min_duration_ms < max_duration_ms")
        if self.end_gap_ms <= 0:
            raise ValueError("end_gap_ms must be > 0")
        if self.max_frames < self.start_frames:
            raise ValueError("max_frames must be >= start_frames")
        if self.min_hand_speed is not None and not self.min_hand_speed > 0:
            raise ValueError("min_hand_speed must be > 0 or None")
        if self.motion_window_ms <= 0:
            raise ValueError("motion_window_ms must be > 0")
        if self.pre_roll_ms < 0:
            raise ValueError("pre_roll_ms must be >= 0")
        if self.keep_hand_speed is not None:
            if self.min_hand_speed is None:
                raise ValueError("keep_hand_speed needs min_hand_speed")
            if not 0 < self.keep_hand_speed <= self.min_hand_speed:
                raise ValueError("need 0 < keep_hand_speed <= min_hand_speed")


# Canlı sunucunun ayarı. Hareket kuralı + histerezis, kayıtlı oturumlarla
# seçildi (experiments/segmentation/README.md, 2026-12-11): ellerin kadrajda
# durduğu oturumda 13/13 hareket, 4 s sınırında kesilen klip yok. Yalnızca
# görünürlüğe bakan SegmenterConfig() varsayılanı aynı oturumda klipleri
# 4 s sınırında kesiyordu. pre_roll_ms de aynı kayıtlarla seçildi (2026-12-26).
# Hız eşikleri ve end_gap_ms, BosphorusSign22k hastane klipleriyle güncellendi:
# eski ayar (1.0 / 0.5 / 300) sabit duruşlarda işareti bölüyordu. Bedeli: sonuç
# ~0.3 s geç gelir ve ~0.5 s'den kısa arayla yapılan iki işaret birleşebilir.
# Eğitim klipleri de bu ayarla kesilir; değişirse model yeniden eğitilmelidir.
LIVE_CONFIG = SegmenterConfig(
    min_hand_speed=0.8, keep_hand_speed=0.3, end_gap_ms=500, pre_roll_ms=300
)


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

    def extend(self, other: _Buffer) -> None:
        self.ts.extend(other.ts)
        self.landmarks.extend(other.landmarks)
        self.mask.extend(other.mask)
        self.active.extend(other.active)

    def drop_first(self, count: int) -> None:
        del self.ts[:count], self.landmarks[:count], self.mask[:count], self.active[:count]


class SignSegmenter:
    """Bağlantı başına bir örnek tutulur; push() her kare için çağrılır."""

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self._recording = False
        self._streak: _Buffer = _Buffer()  # IDLE iken art arda aktif kareler
        self._clip: _Buffer = _Buffer()  # RECORDING iken klip kareleri
        self._pre_roll: _Buffer = _Buffer()  # IDLE iken seriden önceki son kareler
        self._lead = 0  # klibin başındaki ön kayıt karesi sayısı
        self._last_active_ts = -1
        self._last_ts = -1
        # El başına (ts, merkez xy) geçmişi; hareket kuralı için.
        self._tracks: dict[int, deque[tuple[int, np.ndarray]]] = {}

    @property
    def recording(self) -> bool:
        return self._recording

    def reset(self) -> None:
        self._recording = False
        self._streak.clear()
        self._clip.clear()
        self._pre_roll.clear()
        self._lead = 0
        self._last_active_ts = -1

    def _raised_hands(self, landmarks: np.ndarray, mask: np.ndarray) -> list[slice]:
        if not mask.any():
            # Normalizasyon geçersiz kareyi tamamen maskeler (omuz yok).
            return []
        out = []
        for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
            if not mask[sl].any():
                continue
            wrist_y = landmarks[sl.start, 1]
            if self.config.max_wrist_y is None or wrist_y < self.config.max_wrist_y:
                out.append(sl)
        return out

    def is_active(self, landmarks: np.ndarray, mask: np.ndarray) -> bool:
        """Kare işaret yapılıyor gibi mi (geçerli kare + görünür, kalkık el).

        Hareket kuralını içermez; o, zaman geçmişi gerektirdiği için push()
        içinde uygulanır.
        """
        return bool(self._raised_hands(landmarks, mask))

    def hand_speed(self, hand_start: int) -> float | None:
        """Elin son pencere içindeki ortalama hızı (omuz genişliği / s).

        Geçmiş pencerenin yarısından kısaysa None (henüz bilinmiyor).
        """
        track = self._tracks.get(hand_start)
        if not track:
            return None
        (t0, c0), (t1, c1) = track[0], track[-1]
        if t1 - t0 < self.config.motion_window_ms / 2:
            return None
        return float(np.linalg.norm(c1 - c0) / (t1 - t0) * 1000.0)

    def _update_tracks(self, ts: int, landmarks: np.ndarray, mask: np.ndarray) -> None:
        window = self.config.motion_window_ms
        for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
            visible = mask[sl]
            if not mask.any() or not visible.any():
                self._tracks.pop(sl.start, None)
                continue
            center = landmarks[sl][visible, :2].mean(axis=0)
            track = self._tracks.setdefault(sl.start, deque())
            track.append((ts, center))
            # Pencereden eski kayıtlar atılır; uzun boşlukta geçmiş tamamen düşer.
            while track and ts - track[0][0] > window:
                track.popleft()

    def _frame_active(self, ts: int, landmarks: np.ndarray, mask: np.ndarray) -> bool:
        raised = self._raised_hands(landmarks, mask)
        min_speed = self.config.min_hand_speed
        if min_speed is None:
            return bool(raised)
        self._update_tracks(ts, landmarks, mask)
        # Kayıt sürerken düşük eşik: işaretin yavaş anları klibi bölmez.
        if self._recording and self.config.keep_hand_speed is not None:
            min_speed = self.config.keep_hand_speed
        for sl in raised:
            speed = self.hand_speed(sl.start)
            if speed is not None and speed >= min_speed:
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

        active = self._frame_active(ts, landmarks, mask)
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
        # Uzun boşluk sonrası gelen kare eski seriyle ya da ön kayıtla birleştirilmez.
        previous = self._streak.ts or self._pre_roll.ts
        if previous and ts - previous[-1] >= cfg.end_gap_ms:
            self._streak.clear()
            self._pre_roll.clear()
        if not active:
            # Yarım kalan seri de gelecek işaretin ön kaydı olabilir.
            self._pre_roll.extend(self._streak)
            self._streak.clear()
            self._pre_roll.append(ts, landmarks, mask, False)
            self._trim_pre_roll(ts)
            return events
        self._streak.append(ts, landmarks, mask, True)
        self._trim_pre_roll(self._streak.ts[0])
        if len(self._streak.ts) < cfg.start_frames:
            return events
        self._recording = True
        self._lead = len(self._pre_roll.ts)
        self._clip = self._pre_roll
        self._clip.extend(self._streak)
        self._streak = _Buffer()
        self._pre_roll = _Buffer()
        self._last_active_ts = ts
        events.append(SegmentEvent("start", ts=self._clip.ts[self._lead]))
        # Başlangıç kareleri tek başına süre sınırını aşamaz; yine de kontrol edilir.
        events.extend(self._check_max(ts))
        return events

    def _trim_pre_roll(self, ts: int) -> None:
        """ts anından pre_roll_ms'ten daha eski kareleri tampondan atar."""
        if self.config.pre_roll_ms == 0:
            self._pre_roll.clear()
            return
        oldest = ts - self.config.pre_roll_ms
        self._pre_roll.drop_first(sum(t < oldest for t in self._pre_roll.ts))

    def flush(self) -> list[SegmentEvent]:
        """Bağlantı kapanırken ya da senaryo değişirken yarım klibi bitirir."""
        if not self._recording:
            self.reset()
            return []
        return [self._finish(self._clip.ts[-1], reason="flush")]

    def _check_max(self, ts: int) -> list[SegmentEvent]:
        if ts - self._clip.ts[self._lead] >= self.config.max_duration_ms:
            return [self._finish(ts, reason="max_duration")]
        if len(self._clip.ts) - self._lead >= self.config.max_frames:
            return [self._finish(ts, reason="max_frames")]
        return []

    def _finish(self, ts: int, reason: str) -> SegmentEvent:
        buf, lead = self._clip, self._lead
        # Sondaki aktif olmayan kareler klibe girmez.
        last = max(i for i, a in enumerate(buf.active) if a)
        clip = Clip(
            landmarks=np.stack(buf.landmarks[: last + 1]),
            mask=np.stack(buf.mask[: last + 1]),
            ts_start=buf.ts[0],
            ts_end=buf.ts[last],
        )
        active_ms = buf.ts[last] - buf.ts[lead]
        self._clip = _Buffer()
        self.reset()
        # Klibe girmeyen son kareler hemen ardından gelen işaretin başı olabilir.
        buf.drop_first(last + 1)
        self._pre_roll = buf
        self._trim_pre_roll(ts)
        if active_ms < self.config.min_duration_ms:
            return SegmentEvent("discard", ts=ts, reason="too_short")
        return SegmentEvent("end", ts=ts, clip=clip, reason=reason)
