"""Landmark klip veri seti, veri artırma ve batch birleştirme (collate).

Girdi sözleşmesi src/preprocessing ile aynıdır:
    landmarks: (T, 55, 3) float32, NORMALİZE edilmiş (omuz merkezli, omuz
               genişliği birimli).
    mask:      (T, 55) bool; False noktaların değeri 0.0.

.npz dosyaları src/extraction/batch.py çıktısıdır. Okuma sırası:
    1. "normalized" varsa doğrudan kullanılır (maske: "normalized_mask",
       yoksa "mask").
    2. Yoksa HAM "landmarks" + "mask" + "aspect_ratio" ile
       normalize_sequence uygulanır. aspect_ratio yoksa ValueError: ham veri
       sessizce normalize edilmiş gibi kullanılmaz (train-serve skew).
Dosyada "contract_version" varsa schema.CONTRACT_VERSION ile aynı olmalıdır.
Etiketler dosyadan değil, dışarıdan verilen kayıt listesinden (manifest) alınır.

Batch sözleşmesi (collate_fn çıktısı):
    landmarks: (B, T_max, 55, 3) float32
    mask:      (B, T_max, 55) bool
    pad_mask:  (B, T_max) bool, True = DOLGU (PyTorch key_padding_mask kuralı)
    lengths:   (B,) int64, gerçek kare sayısı
    labels:    (B,) int64
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.normalize import normalize_sequence
from src.preprocessing.schema import CONTRACT_VERSION, NUM_COORDS, NUM_LANDMARKS

from .distortions import crop_to_frame, drop_idle_hand, mirror_clip, resample_clip


def validate_clip(landmarks: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Klibi doğrular ve temizler.

    Sonlu olmayan (NaN, Inf) noktalar eksik sayılır (maske False). Maskesiz
    noktalar 0.0 yapılır. Dönüş: (float32 landmarks, bool mask), kopya.
    """
    lm = np.array(landmarks, dtype=np.float32, copy=True)
    mk = np.array(mask, dtype=bool, copy=True)
    if lm.ndim != 3 or lm.shape[1:] != (NUM_LANDMARKS, NUM_COORDS) or mk.shape != lm.shape[:2]:
        raise ValueError(
            f"expected (T, {NUM_LANDMARKS}, {NUM_COORDS}) landmarks and (T, {NUM_LANDMARKS}) mask, "
            f"got {lm.shape} and {mk.shape}"
        )
    if lm.shape[0] == 0:
        raise ValueError("clip must have at least one frame")
    finite = np.all(np.isfinite(lm), axis=-1)
    mk &= finite
    lm[~mk] = 0.0
    return lm, mk


def _check_contract_version(path: str | Path, data, required: bool) -> None:
    """Dosyanın landmark sözleşmesi sürümü kodunkiyle aynı olmalı.

    Sürüm alanı yoksa yalnızca required=True iken hata verilir (tek video
    çıkarıcısının eski çıktılarında alan bulunmaz).
    """
    if "contract_version" not in data.files:
        if required:
            raise ValueError(f"{path}: missing 'contract_version'; re-extract with src.extraction.batch")
        return
    found = str(data["contract_version"])
    if found != CONTRACT_VERSION:
        raise ValueError(
            f"{path}: contract_version {found!r} does not match the code's {CONTRACT_VERSION!r}; re-extract"
        )


def load_npz_clip(path: str | Path, require_version: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Bir .npz landmark klibini yükler ve normalize edilmiş halde döner."""
    with np.load(Path(path), allow_pickle=False) as data:
        _check_contract_version(path, data, require_version)
        files = set(data.files)
        if "normalized" in files:
            mask_key = "normalized_mask" if "normalized_mask" in files else "mask"
            if mask_key not in files:
                raise KeyError(f"{path}: 'normalized' needs 'normalized_mask' or 'mask'")
            return validate_clip(data["normalized"], data[mask_key])
        if {"landmarks", "mask"} <= files:
            if "aspect_ratio" not in files:
                raise ValueError(
                    f"{path}: raw 'landmarks' need 'aspect_ratio' to be normalized; "
                    "refusing to use raw values as normalized"
                )
            raw, mask = validate_clip(data["landmarks"], data["mask"])
            aspect = np.asarray(data["aspect_ratio"], dtype=np.float64)
            if aspect.size != 1 and aspect.shape != (raw.shape[0],):
                raise ValueError(f"{path}: aspect_ratio must be a scalar or (T,)")
            aspect = float(aspect) if aspect.size == 1 else aspect
            norm, norm_mask = normalize_sequence(raw, mask, aspect_ratio=aspect)
            return validate_clip(norm, norm_mask)
    raise KeyError(f"{path}: expected 'normalized' or raw 'landmarks' + 'mask' + 'aspect_ratio'")


@dataclass(frozen=True)
class AugmentConfig:
    """Veri artırma ayarları. Değerler normalize koordinat uzayındadır."""

    scale_range: float = 0.1  # ölçek çarpanı [1 - s, 1 + s]
    rotation_deg: float = 10.0  # düzlem içi (x, y) dönme, +/- derece
    speed_range: float = 0.2  # zaman hızı çarpanı [1 - r, 1 + r]
    min_crop_ratio: float = 0.85  # rastgele kırpmada korunacak en az kare oranı
    joint_drop_prob: float = 0.05  # nokta başına maskeleme olasılığı
    frame_drop_prob: float = 0.05  # kare başına tamamen maskeleme olasılığı
    min_frames: int = 4  # artırma sonrası en az kare sayısı
    # Canlı kamera bozulmaları (bkz. distortions.py). Varsayılan kapalı;
    # LIVE_AUGMENT ön ayarı açar.
    idle_hand_drop_prob: float = 0.0  # boşta duran eli maskeleme olasılığı
    crop_prob: float = 0.0  # dar kadraj olasılığı
    crop_bottom_range: tuple[float, float] = (1.0, 1.8)  # alt kenar, omuz genişliği
    crop_half_width_range: tuple[float, float] = (1.1, 2.0)  # yan kenar
    crop_masked_prob: float = 0.5  # dışarıda kalan poz noktası maskelensin mi
    crop_noise_std: float = 0.25  # maskelenmeyen dış noktaya eklenen gürültü
    low_fps_prob: float = 0.0  # kare seyreltme olasılığı
    low_fps_max_step: float = 4.0  # kare sayısı en çok bu kata bölünür
    low_fps_min_frames: int = 12  # seyreltme bunun altına indirmez
    mirror_prob: float = 0.0  # aynalama (öbür el) olasılığı; MIRROR_AUGMENT açar

    def __post_init__(self) -> None:
        # Sınırlar bozuk ayarın sessizce çalışmasını engeller.
        if not 0.0 <= self.scale_range < 1.0:
            raise ValueError("scale_range must be in [0, 1)")
        if not 0.0 <= self.rotation_deg <= 180.0:
            raise ValueError("rotation_deg must be in [0, 180]")
        if not 0.0 <= self.speed_range < 1.0:
            raise ValueError("speed_range must be in [0, 1)")
        if not 0.0 < self.min_crop_ratio <= 1.0:
            raise ValueError("min_crop_ratio must be in (0, 1]")
        for name in (
            "joint_drop_prob",
            "frame_drop_prob",
            "idle_hand_drop_prob",
            "crop_prob",
            "crop_masked_prob",
            "low_fps_prob",
            "mirror_prob",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        for name in ("crop_bottom_range", "crop_half_width_range"):
            low, high = getattr(self, name)
            if not 0.0 < low <= high:
                raise ValueError(f"{name} must be 0 < low <= high")
        if self.crop_noise_std < 0:
            raise ValueError("crop_noise_std must be >= 0")
        if self.low_fps_max_step < 1.0:
            raise ValueError("low_fps_max_step must be >= 1")
        if self.low_fps_min_frames < 1:
            raise ValueError("low_fps_min_frames must be >= 1")


# `--live-augment` ön ayarı. Olasılıklar ölçülmüş bir dağılım değil, başlangıç
# değerleridir; etkisi bozulmuş test tablosundan okunur.
LIVE_AUGMENT: dict[str, float] = {"idle_hand_drop_prob": 0.5, "crop_prob": 0.5, "low_fps_prob": 0.5}


# `--mirror-augment` ön ayarı. Yalnızca eğitimde kullanılır. Elle ya da yönle
# ayrışan işaretleri karıştırabilir; kelime çiftleri ayrıca kontrol edilmeli.
MIRROR_AUGMENT: dict[str, float] = {"mirror_prob": 0.5}


def augment_clip(
    landmarks: np.ndarray,
    mask: np.ndarray,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek klibe hafif artırma uygular. mask=False noktalar 0.0 kalır."""
    lm = landmarks.astype(np.float32, copy=True)
    mk = mask.copy()
    t = lm.shape[0]

    # 1) Zaman kırpma: en az min_crop_ratio kadar ardışık kare korunur.
    if cfg.min_crop_ratio < 1.0 and t > cfg.min_frames:
        keep = max(cfg.min_frames, int(math.ceil(t * rng.uniform(cfg.min_crop_ratio, 1.0))))
        keep = min(keep, t)
        start = int(rng.integers(0, t - keep + 1))
        lm, mk = lm[start : start + keep], mk[start : start + keep]
        t = keep

    # 2) Zaman yeniden örnekleme (hız değişimi).
    if cfg.speed_range > 0:
        speed = rng.uniform(1.0 - cfg.speed_range, 1.0 + cfg.speed_range)
        new_t = max(min(cfg.min_frames, t), int(round(t / speed)))
        lm, mk = resample_clip(lm, mk, new_t)
        lm, mk = lm.copy(), mk.copy()
        t = new_t

    if cfg.mirror_prob > 0 and rng.random() < cfg.mirror_prob:
        lm, mk = mirror_clip(lm, mk)

    # Canlı kamera bozulmaları. Olasılığı 0 olan adım rastgele sayı çekmez,
    # böylece kapalıyken sonuç eskisiyle aynıdır. Ölçek ve dönmeden önce
    # uygulanır: eşikler omuz birimindedir.
    if cfg.idle_hand_drop_prob > 0 and rng.random() < cfg.idle_hand_drop_prob:
        lm, mk = drop_idle_hand(lm, mk)
    if cfg.crop_prob > 0 and rng.random() < cfg.crop_prob:
        lm, mk = crop_to_frame(
            lm,
            mk,
            bottom=rng.uniform(*cfg.crop_bottom_range),
            half_width=rng.uniform(*cfg.crop_half_width_range),
            rng=rng,
            masked=rng.random() < cfg.crop_masked_prob,
            noise_std=cfg.crop_noise_std,
        )
    if cfg.low_fps_prob > 0 and rng.random() < cfg.low_fps_prob:
        step = rng.uniform(1.0, cfg.low_fps_max_step)
        new_t = max(min(cfg.low_fps_min_frames, t), int(round(t / step)))
        lm, mk = resample_clip(lm, mk, new_t)
        lm, mk = lm.copy(), mk.copy()
        t = new_t

    # 3) Ölçek ve düzlem içi dönme (orijin omuz merkezi).
    scale = rng.uniform(1.0 - cfg.scale_range, 1.0 + cfg.scale_range) if cfg.scale_range > 0 else 1.0
    theta = math.radians(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg)) if cfg.rotation_deg > 0 else 0.0
    c, s = math.cos(theta), math.sin(theta)
    x, y = lm[..., 0].copy(), lm[..., 1].copy()
    lm[..., 0] = (c * x - s * y) * scale
    lm[..., 1] = (s * x + c * y) * scale
    lm[..., 2] *= scale

    # 4) Nokta ve kare maskeleme.
    if cfg.joint_drop_prob > 0:
        mk &= rng.random(mk.shape) >= cfg.joint_drop_prob
    if cfg.frame_drop_prob > 0:
        mk &= (rng.random(t) >= cfg.frame_drop_prob)[:, None]

    lm[~mk] = 0.0
    return lm.astype(np.float32), mk


class LandmarkClipDataset(Dataset):
    """Bellekteki kliplerden oluşan veri seti.

    Artırma, (seed, epoch, indeks) üçlüsünden türetilen RNG ile yapılır; bu
    yüzden sonuç DataLoader işçi sayısından ve sırasından bağımsızdır.
    Her epoch başında set_epoch() çağrılmalıdır.
    """

    def __init__(
        self,
        clips: Sequence[tuple[np.ndarray, np.ndarray]],
        labels: Sequence[int],
        augment: AugmentConfig | None = None,
        seed: int = 42,
        max_frames: int | None = None,
    ) -> None:
        if len(clips) != len(labels):
            raise ValueError("clips and labels must have the same length")
        self._clips = list(clips)
        self.labels = [int(l) for l in labels]
        self.augment = augment
        self.seed = int(seed)
        self.max_frames = max_frames
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.labels)

    def _load(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        lm, mk = self._clips[idx]
        return validate_clip(lm, mk)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        lm, mk = self._load(idx)
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, self.epoch, int(idx)])
            lm, mk = augment_clip(lm, mk, self.augment, rng)
        if self.max_frames is not None and lm.shape[0] > self.max_frames:
            lm, mk = resample_clip(lm, mk, self.max_frames)
        return {
            "landmarks": torch.from_numpy(np.ascontiguousarray(lm, dtype=np.float32)),
            "mask": torch.from_numpy(np.ascontiguousarray(mk, dtype=bool)),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class NpzClipDataset(LandmarkClipDataset):
    """.npz dosyalarını tembel (lazy) yükleyen veri seti."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        labels: Sequence[int],
        augment: AugmentConfig | None = None,
        seed: int = 42,
        max_frames: int | None = None,
    ) -> None:
        super().__init__([], [], augment=augment, seed=seed, max_frames=max_frames)
        if len(paths) != len(labels):
            raise ValueError("paths and labels must have the same length")
        self.paths = [Path(p) for p in paths]
        self.labels = [int(l) for l in labels]

    def _load(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        return load_npz_clip(self.paths[idx])


def collate_fn(batch: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Değişken uzunluklu klipleri sağdan sıfırla doldurur, pad_mask üretir."""
    if not batch:
        raise ValueError("empty batch")
    lengths = torch.tensor([item["landmarks"].shape[0] for item in batch], dtype=torch.long)
    b, t_max = len(batch), int(lengths.max())
    landmarks = torch.zeros((b, t_max, NUM_LANDMARKS, NUM_COORDS), dtype=torch.float32)
    mask = torch.zeros((b, t_max, NUM_LANDMARKS), dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["landmarks"].shape[0]
        landmarks[i, :n] = item["landmarks"]
        mask[i, :n] = item["mask"]
    pad_mask = torch.arange(t_max)[None, :] >= lengths[:, None]
    labels = torch.stack([item["label"] for item in batch])
    return {
        "landmarks": landmarks,
        "mask": mask,
        "pad_mask": pad_mask,
        "lengths": lengths,
        "labels": labels,
    }
