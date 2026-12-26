"""Eğitim, doğrulama, erken durdurma, kalibrasyon ve deney özeti.

Tekrarlanabilirlik:
    - set_seed() Python, numpy ve torch RNG'lerini sabitler.
    - DataLoader karıştırması sabit seed'li bir torch.Generator ile yapılır.
    - Veri artırma (seed, epoch, indeks) ile belirlenir (dataset.py).
    - Ayarlar ve sonuçlar output_dir içinde yan yana yazılır.

Çıktılar (yalnızca output_dir altına, repoya girmez):
    best.pt         en iyi doğrulama kaybındaki model + sıcaklık
    summary.json    ayarlar, epoch geçmişi, metrikler, ortam bilgisi
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .architectures import ModelConfig, build_model, count_parameters
from .calibration import TemperatureScaler, expected_calibration_error, softmax_np
from .dataset import collate_fn

CHECKPOINT_NAME = "best.pt"
SUMMARY_NAME = "summary.json"
CHECKPOINT_VERSION = 1
DEVICE_ENV = "ELCI_DEVICE"


def set_seed(seed: int) -> None:
    """Bütün RNG'leri sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU, CUDA ve MPS üreticilerini de besler


def select_device(preferred: str | None = None) -> torch.device:
    """Cihaz seçimi: açık tercih > ELCI_DEVICE > CUDA > MPS > CPU."""
    choice = preferred or os.environ.get(DEVICE_ENV) or "auto"
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if choice.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if choice == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(choice)


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    patience: int = 8  # erken durdurma: iyileşmesiz epoch sayısı
    min_delta: float = 1e-4
    device: str = "auto"
    num_workers: int = 0
    calibrate: bool = True
    ece_bins: int = 15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    seconds: float


@dataclass
class TrainResult:
    checkpoint_path: Path
    summary_path: Path
    best_epoch: int
    temperature: float
    history: list[EpochRecord] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def _batch_to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Modeli değerlendirme kipinde çalıştırıp (N, C) logit ve (N,) etiket döner."""
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        b = _batch_to(batch, device)
        logits = model(b["landmarks"], b["mask"], b["pad_mask"])
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_config: ModelConfig,
    labels: Sequence[str],
    temperature: float = 1.0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Yalnızca tensör ve basit tipler yazılır (weights_only=True ile yüklenebilir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "model_config": model_config.to_dict(),
        "labels": list(labels),
        "temperature": float(temperature),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    # Atomik yazma: geçici dosyaya yaz, sonra yerine taşı (yarım dosya kalmaz).
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if data.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version: {data.get('version')}")
    return data


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            b = _batch_to(batch, device)
            logits = model(b["landmarks"], b["mask"], b["pad_mask"])
            loss = loss_fn(logits, b["labels"])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            n = b["labels"].shape[0]
            total_loss += float(loss.detach()) * n
            correct += int((logits.argmax(dim=1) == b["labels"]).sum())
            count += n
    return total_loss / max(count, 1), correct / max(count, 1)


def train(
    model_config: ModelConfig,
    train_config: TrainConfig,
    train_dataset: Dataset,
    val_dataset: Dataset,
    labels: Sequence[str],
    output_dir: str | Path,
    experiment_name: str = "experiment",
) -> TrainResult:
    """Modeli eğitir, en iyi checkpoint'i kaydeder, kalibre eder, özet yazar."""
    if len(labels) != model_config.num_classes:
        raise ValueError("len(labels) must equal model_config.num_classes")
    if train_config.epochs < 1:
        raise ValueError("epochs must be >= 1")
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("train_dataset and val_dataset must not be empty")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(train_config.seed)
    device = select_device(train_config.device)

    model = build_model(model_config).to(device)
    generator = torch.Generator().manual_seed(train_config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=train_config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=train_config.num_workers,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(train_config.epochs, 1))
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=train_config.label_smoothing)
    val_loss_fn = nn.CrossEntropyLoss()

    ckpt_path = out / CHECKPOINT_NAME
    history: list[EpochRecord] = []
    best_loss, best_epoch, stale = math.inf, 0, 0
    started = time.perf_counter()

    for epoch in range(1, train_config.epochs + 1):
        t0 = time.perf_counter()
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = _run_epoch(model, train_loader, device, train_loss_fn, optimizer, train_config.grad_clip)
        va_loss, va_acc = _run_epoch(model, val_loader, device, val_loss_fn, None, 0.0)
        scheduler.step()
        history.append(EpochRecord(epoch, tr_loss, tr_acc, va_loss, va_acc, lr, time.perf_counter() - t0))

        if va_loss < best_loss - train_config.min_delta:
            best_loss, best_epoch, stale = va_loss, epoch, 0
            save_checkpoint(ckpt_path, model, model_config, labels, 1.0, {"epoch": epoch})
        else:
            stale += 1
            if stale >= train_config.patience:
                break

    if best_epoch == 0:
        # Hiçbir epoch iyileşme göstermediyse (ör. kayıp NaN/Inf) eski best.pt yüklenmez.
        raise RuntimeError("training produced no valid best epoch (validation loss never finite)")

    # En iyi ağırlıklar geri yüklenir, doğrulama logitleri ile kalibrasyon yapılır.
    best = load_checkpoint(ckpt_path)
    model.load_state_dict(best["state_dict"])
    val_logits, val_labels = collect_logits(model, val_loader, device)
    probs_raw = softmax_np(val_logits)
    metrics: dict[str, float] = {
        "best_val_loss": float(best_loss),
        "val_acc": float((probs_raw.argmax(1) == val_labels).mean()),
        "ece_before": expected_calibration_error(probs_raw, val_labels, train_config.ece_bins),
    }
    val_errors = int((probs_raw.argmax(1) != val_labels).sum())
    metrics["val_errors"] = float(val_errors)
    # Hatasız doğrulama setinde sıcaklık uydurulmaz (bkz. TemperatureScaler.fit).
    metrics["temperature_fitted"] = float(train_config.calibrate and val_errors > 0)
    temperature = 1.0
    if train_config.calibrate:
        temperature = TemperatureScaler().fit(val_logits, val_labels)
    probs_cal = softmax_np(val_logits / temperature)
    metrics["ece_after"] = expected_calibration_error(probs_cal, val_labels, train_config.ece_bins)
    metrics["temperature"] = float(temperature)
    save_checkpoint(ckpt_path, model, model_config, labels, temperature, {"epoch": best_epoch})

    summary = {
        "experiment": experiment_name,
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "num_parameters": count_parameters(model),
        "num_train": len(train_dataset),
        "num_val": len(val_dataset),
        "labels": list(labels),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "metrics": metrics,
        "history": [asdict(h) for h in history],
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "total_seconds": time.perf_counter() - started,
        "checkpoint": CHECKPOINT_NAME,
    }
    summary_path = out / SUMMARY_NAME
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return TrainResult(ckpt_path, summary_path, best_epoch, temperature, history, metrics)
