"""Güven skoru kalibrasyonu: sıcaklık ölçekleme, ECE ve eşik taraması.

Akış:
    1. Doğrulama setinde ham logit toplanır.
    2. TemperatureScaler NLL'i en aza indiren tek pozitif T'yi öğrenir.
    3. Kalibre logit = ham logit / T. predictor.py bunu döner.
    4. Senaryo eşiği, Recognizer ile aynı yöntemle (senaryo dışı sınıflar
       atılır, softmax yeniden alınır) doğrulama setinde taranır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn


class TemperatureScaler(nn.Module):
    """Tek parametreli sıcaklık ölçekleme. T = exp(log_t) her zaman pozitif."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if not init_temperature > 0:
            raise ValueError("init_temperature must be positive")
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(init_temperature))))

    @property
    def temperature(self) -> float:
        return float(self.log_temperature.detach().exp())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_temperature.exp()

    def fit(
        self,
        logits: torch.Tensor | np.ndarray,
        labels: torch.Tensor | np.ndarray,
        max_iter: int = 200,
        lr: float = 0.05,
    ) -> float:
        """Doğrulama logitleri üzerinde NLL'i LBFGS ile en aza indirir; T'yi döner.

        Hiç hata yoksa T belirlenemez: NLL, T sıfıra gittikçe azalır ve güven
        skoru her örnekte 1.0'a yaklaşır. Bu durumda T değiştirilmez.
        """
        x = torch.as_tensor(np.asarray(logits) if isinstance(logits, np.ndarray) else logits)
        y = torch.as_tensor(np.asarray(labels) if isinstance(labels, np.ndarray) else labels)
        x = x.detach().to(torch.float64).cpu()
        y = y.detach().to(torch.long).cpu()
        if x.ndim != 2 or y.shape != (x.shape[0],) or x.shape[0] == 0:
            raise ValueError("expected (N, C) logits and (N,) labels with N > 0")
        if not torch.isfinite(x).all():
            raise ValueError("logits must be finite")

        if bool((x.argmax(dim=1) == y).all()):
            return self.temperature

        # Optimizasyon float64 ve CPU'da yapılır; parametre sonra geri yazılır.
        log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            log_t.copy_(self.log_temperature.detach().to(torch.float64))
        optimizer = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")
        loss_fn = nn.CrossEntropyLoss()

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = loss_fn(x / log_t.exp(), y)
            loss.backward()
            return loss

        optimizer.step(closure)
        if not bool(torch.isfinite(log_t)):
            # Optimizasyon patlarsa güvenli geri dönüş: T = 1.0 (ölçekleme yok).
            log_t = torch.zeros((), dtype=torch.float64)
        with torch.no_grad():
            # Aşırı değerlere karşı makul aralıkta tutulur.
            value = log_t.clamp(float(np.log(1e-2)), float(np.log(1e2)))
            self.log_temperature.copy_(value.to(self.log_temperature.dtype))
        return self.temperature


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Sayısal olarak kararlı satır bazlı softmax (numpy)."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """En yüksek olasılığa göre eşit genişlikli kutularla ECE.

    ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.shape != (p.shape[0],) or p.shape[0] == 0:
        raise ValueError("expected (N, C) probs and (N,) labels with N > 0")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Kutu (lo, hi]; 0 güveni ilk kutuya düşer.
    bins = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(conf)
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += sel.sum() / n * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    coverage: float  # kabul edilen örnek oranı (geri kalanı "repeat")
    selective_accuracy: float  # kabul edilenlerdeki doğruluk
    accepted: int
    total: int


def scenario_probs(
    logits: np.ndarray, labels: np.ndarray, class_ids: Sequence[int] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Recognizer ile aynı senaryo filtresi.

    Gerçek etiketi senaryoda olmayan örnekler atılır; kalan logitler senaryo
    sınıflarına indirgenir ve softmax yeniden alınır. Etiketler senaryo içi
    indekse çevrilir.
    """
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if class_ids is None:
        return softmax_np(x), y
    ids = np.array(sorted(set(int(i) for i in class_ids)), dtype=np.int64)
    if ids.size == 0:
        raise ValueError("class_ids must not be empty")
    remap = {int(c): i for i, c in enumerate(ids)}
    keep = np.isin(y, ids)
    sub_y = np.array([remap[int(v)] for v in y[keep]], dtype=np.int64)
    return softmax_np(x[keep][:, ids]), sub_y


def sweep_thresholds(
    logits: np.ndarray,
    labels: np.ndarray,
    class_ids: Sequence[int] | None = None,
    thresholds: Sequence[float] | None = None,
) -> list[ThresholdPoint]:
    """Senaryo bazlı güven eşiği taraması (kapsam ve seçici doğruluk)."""
    probs, y = scenario_probs(logits, labels, class_ids)
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    total = len(y)
    conf = probs.max(axis=1) if total else np.zeros(0)
    correct = probs.argmax(axis=1) == y if total else np.zeros(0, dtype=bool)
    points = []
    for th in thresholds:
        acc_mask = conf >= th
        accepted = int(acc_mask.sum())
        points.append(
            ThresholdPoint(
                threshold=float(th),
                coverage=accepted / total if total else 0.0,
                selective_accuracy=float(correct[acc_mask].mean()) if accepted else 0.0,
                accepted=accepted,
                total=total,
            )
        )
    return points


def select_threshold(points: Sequence[ThresholdPoint], target_accuracy: float) -> ThresholdPoint | None:
    """Hedef seçici doğruluğu sağlayan en yüksek kapsamlı (en düşük) eşiği seçer."""
    ok = [p for p in points if p.accepted > 0 and p.selective_accuracy >= target_accuracy]
    if not ok:
        return None
    return max(ok, key=lambda p: (p.coverage, -p.threshold))
