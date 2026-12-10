"""TorchSignPredictor: src/api/inference.SignPredictor sözleşmesinin PyTorch uygulaması.

    labels: Sequence[str]
    predict_logits(landmarks (T, 55, 3), mask (T, 55)) -> (C,) float32

Dönen logit KALİBRE edilmiştir (ham logit / sıcaklık). Softmax, senaryo
filtresi ve güven eşiği Recognizer'ın işidir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .architectures import ModelConfig, build_model
from .dataset import resample_clip, validate_clip
from .trainer import load_checkpoint, select_device


class TorchSignPredictor:
    """Eğitilmiş modeli tek klip tahmini için sarar."""

    def __init__(
        self,
        model: nn.Module,
        labels: Sequence[str],
        temperature: float = 1.0,
        max_frames: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if not (np.isfinite(temperature) and temperature > 0):
            raise ValueError("temperature must be positive and finite")
        self.labels: tuple[str, ...] = tuple(labels)
        if not self.labels:
            raise ValueError("labels must not be empty")
        self.temperature = float(temperature)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        cfg = getattr(model, "cfg", None)
        self.max_frames = max_frames if max_frames is not None else getattr(cfg, "max_frames", None)
        if cfg is not None and cfg.num_classes != len(self.labels):
            raise ValueError("model num_classes does not match number of labels")

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str | torch.device | None = "cpu"
    ) -> "TorchSignPredictor":
        """trainer.save_checkpoint çıktısından yükler. device=None ise otomatik seçim."""
        data = load_checkpoint(path)
        cfg = ModelConfig.from_dict(data["model_config"])
        model = build_model(cfg)
        model.load_state_dict(data["state_dict"])
        dev = select_device("auto") if device is None else device
        return cls(model, data["labels"], temperature=data["temperature"], device=dev)

    @torch.no_grad()
    def predict_logits(self, landmarks: np.ndarray, mask: np.ndarray) -> np.ndarray:
        lm, mk = validate_clip(landmarks, mask)
        # Sabit konum kodlaması sınırını aşan klipler model içinde yeniden örneklenir.
        if self.max_frames is not None and lm.shape[0] > self.max_frames:
            lm, mk = resample_clip(lm, mk, self.max_frames)
        x = torch.from_numpy(np.ascontiguousarray(lm))[None].to(self.device)
        m = torch.from_numpy(np.ascontiguousarray(mk))[None].to(self.device)
        logits = self.model(x, m, None)[0] / self.temperature
        return logits.float().cpu().numpy().astype(np.float32)
