"""İşaret tanıma modelleri: SignBiLSTM (temel model) ve SignTransformer.

İki model aynı girdiyi alır:
    landmarks: (B, T, 55, 3) float32, normalize
    mask:      (B, T, 55) bool, True = nokta tespit edildi
    pad_mask:  (B, T) bool, True = DOLGU (isteğe bağlı; yoksa dolgu yok)
Çıktı: (B, C) ham (kalibre EDİLMEMİŞ) logit. Sıcaklık ölçeklemesi
src/models/predictor.py içinde uygulanır.

Kare özelliği (FeatureProjection):
    [koordinatlar * maske (165), maske (55), isteğe bağlı hız (165)]
Hız, yalnızca nokta hem bu karede hem önceki karede görünürse hesaplanır;
aksi halde 0.0. İlk karenin hızı 0.0'dır.
"""

from __future__ import annotations

import math
import platform
import sys
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch
from torch import nn

from src.preprocessing.schema import NUM_COORDS, NUM_LANDMARKS

ARCHITECTURES = ("bilstm", "transformer")


@dataclass
class ModelConfig:
    """İki mimari için ortak ayar. Checkpoint'e sözlük olarak yazılır."""

    arch: str = "transformer"
    num_classes: int = 226
    num_landmarks: int = NUM_LANDMARKS
    num_coords: int = NUM_COORDS
    use_velocity: bool = True
    d_model: int = 128
    dropout: float = 0.1
    max_frames: int = 128
    # BiLSTM
    lstm_hidden: int = 128
    lstm_layers: int = 2
    # Transformer
    n_heads: int = 4
    n_layers: int = 3
    ff_dim: int = 256

    def __post_init__(self) -> None:
        if self.arch not in ARCHITECTURES:
            raise ValueError(f"arch must be one of {ARCHITECTURES}, got {self.arch!r}")
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if self.arch == "transformer" and self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**dict(data))


def _default_pad_mask(landmarks: torch.Tensor) -> torch.Tensor:
    b, t = landmarks.shape[:2]
    return torch.zeros((b, t), dtype=torch.bool, device=landmarks.device)


def _sanitize(
    landmarks: torch.Tensor, mask: torch.Tensor, pad_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN/Inf ve maskesiz noktaları sıfırlar; dolgu karelerini maskeden çıkarır."""
    finite = torch.isfinite(landmarks).all(dim=-1)
    valid = mask.bool() & finite & ~pad_mask[:, :, None]
    clean = torch.where(valid[..., None], landmarks, torch.zeros_like(landmarks))
    return clean, valid


class FeatureProjection(nn.Module):
    """Maske farkında kare özelliği ve d_model boyutuna izdüşüm."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.use_velocity = cfg.use_velocity
        point_dim = cfg.num_landmarks * cfg.num_coords
        in_dim = point_dim + cfg.num_landmarks + (point_dim if cfg.use_velocity else 0)
        self.in_dim = in_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self, landmarks: torch.Tensor, mask: torch.Tensor, pad_mask: torch.Tensor
    ) -> torch.Tensor:
        lm, valid = _sanitize(landmarks, mask, pad_mask)
        b, t = lm.shape[:2]
        parts = [lm.reshape(b, t, -1), valid.to(lm.dtype)]
        if self.use_velocity:
            vel = torch.zeros_like(lm)
            if t > 1:
                both = (valid[:, 1:] & valid[:, :-1])[..., None]
                diff = lm[:, 1:] - lm[:, :-1]
                vel[:, 1:] = torch.where(both, diff, torch.zeros_like(diff))
            parts.append(vel.reshape(b, t, -1))
        return self.proj(torch.cat(parts, dim=-1))


def masked_mean(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    """(B, T, D) dizisinin dolgu dışı karelerdeki ortalaması -> (B, D)."""
    keep = (~pad_mask).to(x.dtype)[..., None]
    total = (x * keep).sum(dim=1)
    count = keep.sum(dim=1).clamp_min(1.0)
    return total / count


def _ensure_one_frame(pad_mask: torch.Tensor) -> torch.Tensor:
    """Tamamı dolgu olan satırda ilk kareyi açar (attention NaN'ını önler)."""
    all_pad = pad_mask.all(dim=1)
    if bool(all_pad.any()):
        pad_mask = pad_mask.clone()
        pad_mask[all_pad, 0] = False
    return pad_mask


def _disable_onednn_on_apple_silicon() -> None:
    """Apple Silicon'da oneDNN'i süreç genelinde kapatır.

    torch 2.16.0 (macOS arm64), no_grad altında gerçek boyuttaki LSTM'de
    "could not create a primitive" hatası verir. Ayar süreç geneline ait
    olduğundan çağrı başına açılıp kapatılmaz: sunucu tahminleri ayrı iş
    parçacıklarında çalışır, biri diğerinin ortasında geri açabilirdi.
    """
    if sys.platform == "darwin" and platform.machine() == "arm64":
        torch.backends.mkldnn.enabled = False


class SignBiLSTM(nn.Module):
    """Temel model: özellik izdüşümü + çift yönlü LSTM + maskeli ortalama."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        _disable_onednn_on_apple_silicon()
        self.cfg = cfg
        self.features = FeatureProjection(cfg)
        self.lstm = nn.LSTM(
            input_size=cfg.d_model,
            hidden_size=cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * cfg.lstm_hidden),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.lstm_hidden, cfg.num_classes),
        )

    def forward(
        self,
        landmarks: torch.Tensor,
        mask: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pad_mask = _ensure_one_frame(_default_pad_mask(landmarks) if pad_mask is None else pad_mask.bool())
        x = self.features(landmarks, mask, pad_mask)
        t = x.shape[1]
        # Uzunluklar CPU'da olmalı (pack_padded_sequence gereği).
        lengths = (~pad_mask).sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=t)
        return self.head(masked_mean(out, pad_mask))


class SinusoidalPositionalEncoding(nn.Module):
    """Sabit sinüs/kosinüs konum kodlaması."""

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        if t > self.pe.shape[0]:
            raise ValueError(f"sequence length {t} exceeds max_frames {self.pe.shape[0]}")
        return x + self.pe[:t][None]


class SignTransformer(nn.Module):
    """Hafif Transformer kodlayıcı + maskeli ortalama havuzlama."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.features = FeatureProjection(cfg)
        self.pos = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_frames)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Nested tensor hızlı yolu kapalı: MPS ve tamamen maskeli satırlarda tutarlı davranış.
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

    def forward(
        self,
        landmarks: torch.Tensor,
        mask: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pad_mask = _ensure_one_frame(_default_pad_mask(landmarks) if pad_mask is None else pad_mask.bool())
        x = self.pos(self.features(landmarks, mask, pad_mask))
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.head(masked_mean(x, pad_mask))


def build_model(cfg: ModelConfig | Mapping[str, Any]) -> nn.Module:
    """Ayardan modeli üretir."""
    if not isinstance(cfg, ModelConfig):
        cfg = ModelConfig.from_dict(cfg)
    if cfg.arch == "bilstm":
        return SignBiLSTM(cfg)
    return SignTransformer(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
