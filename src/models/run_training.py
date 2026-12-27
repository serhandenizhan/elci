"""Manifest ve .npz klasöründen BiLSTM / Transformer eğitimi ve karşılaştırması.

Kullanım:

    python -m src.models.run_training --manifest data/manifest.csv \\
        --data-dir data/landmarks --out-dir runs/exp1 --arch both

Akış:
    1. Manifest okunur (video_path, label, signer_id, sample_id), her örneğin
       <data-dir>/<sample_id>.npz dosyası yüklenir.
    2. Bölme işaretçi bazlıdır ve split.json olarak yazılır. İki mimari aynı
       bölmeyi, aynı seed'i ve aynı veriyi kullanır.
    3. Doğrulama seti erken durdurma ve sıcaklık kalibrasyonu için, test seti
       yalnızca son ölçüm için kullanılır.

Çıktılar (--out-dir altına; repoya girmez):
    split.json, comparison.md, comparison.json
    <arch>/best.pt, summary.json, run_config.json, test_metrics.json,
    predictions.npz (kalibre edilmemiş val ve test logitleri)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.api.segmenter import LIVE_CONFIG
from src.extraction.batch import Sample, check_output_dir, read_manifest
from src.preprocessing.schema import CONTRACT_VERSION
from src.preprocessing.splits import (
    SPLIT_NAMES,
    assert_signer_disjoint,
    split_signers,
)
from src.variants import display_label

from .architectures import ARCHITECTURES, ModelConfig, build_model, count_parameters
from .calibration import expected_calibration_error, softmax_np
from .dataset import LIVE_AUGMENT, MIRROR_AUGMENT, AugmentConfig, LandmarkClipDataset, collate_fn, load_npz_clip
from .distortions import DISTORTIONS, distort_clips
from .trainer import TrainConfig, collect_logits, load_checkpoint, select_device, train
from .trimming import MULTI_POLICIES, trim_clip

TRIM_MODES = ("none", "live")
# Örnek sayısı ortancanın bu oranından az olan işaretçi val/test'e seçilmez.
MIN_EVAL_SHARE = 0.5
CONFIG_SECTIONS = ("model", "train", "augment")


@dataclass
class ClipData:
    """Belleğe yüklenmiş klipler ve yükleme raporu."""

    samples: list[Sample]
    clips: list[tuple[np.ndarray, np.ndarray]]
    report: dict[str, Any]


def _npz_info(path: Path, sample: Sample) -> np.ndarray | None:
    """Dosyadaki meta veriyi manifestle karşılaştırır; zaman damgalarını döner."""
    with np.load(path, allow_pickle=False) as data:
        # Başka bir sınıf listesiyle çıkarılmış eski dosyalar sessizce kullanılmaz.
        for key, expected in (("sample_id", sample.sample_id), ("signer_id", sample.signer_id)):
            if key in data.files and str(data[key]) != expected:
                raise ValueError(f"{path}: {key} is {str(data[key])!r}, manifest says {expected!r}")
        for key in ("timestamps_ms", "ts"):
            if key in data.files:
                return np.asarray(data[key], dtype=np.int64)
    return None


def load_clips(
    samples: Sequence[Sample],
    data_dir: str | Path,
    trim: str = "none",
    trim_multi: str = "longest",
    allow_missing: bool = False,
) -> ClipData:
    """Manifestteki örneklerin kliplerini yükler, istenirse kırpar.

    Etiket manifestten alınır; böylece varyant birleştirme kararı değişince
    videoları yeniden işlemek gerekmez.
    """
    if trim not in TRIM_MODES:
        raise ValueError(f"trim must be one of {TRIM_MODES}")
    root = Path(data_dir)
    missing = [s.sample_id for s in samples if not (root / f"{s.sample_id}.npz").is_file()]
    if missing and not allow_missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(samples)} samples have no .npz in {root} "
            f"(first: {missing[:5]}); pass --allow-missing to train without them"
        )
    skip = set(missing)
    kept, clips = [], []
    split_count = untouched = frames_in = frames_out = 0
    for sample in samples:
        if sample.sample_id in skip:
            continue
        if not sample.label or not sample.signer_id:
            raise ValueError(f"sample {sample.sample_id!r} needs both label and signer_id")
        path = root / f"{sample.sample_id}.npz"
        lm, mk = load_npz_clip(path, require_version=True)
        ts = _npz_info(path, sample)
        frames_in += lm.shape[0]
        if trim == "live":
            if ts is None:
                raise ValueError(f"{path}: trimming needs 'timestamps_ms'")
            lm, mk, n_segments = trim_clip(lm, mk, ts, LIVE_CONFIG, multi=trim_multi)
            split_count += n_segments > 1
            untouched += n_segments == 0
        frames_out += lm.shape[0]
        kept.append(sample)
        clips.append((lm, mk))
    if not kept:
        raise ValueError("no samples to train on")
    report = {
        "manifest_samples": len(samples),
        "used_samples": len(kept),
        "missing_samples": missing,
        "trim": trim,
        "trim_multi": trim_multi if trim == "live" else None,
        "segmenter_config": asdict(LIVE_CONFIG) if trim == "live" else None,
        "clips_split_by_segmenter": int(split_count),
        "clips_without_segment_kept_whole": int(untouched),
        "frames_before": int(frames_in),
        "frames_after": int(frames_out),
    }
    return ClipData(kept, clips, report)


def make_split(
    signers: Sequence[str],
    seed: int,
    val_signers: Sequence[str] | None = None,
    test_signers: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """İşaretçi bölmesi: elle verilen val/test ya da sabit seed ile otomatik.

    signers, örnek başına bir işaretçi kimliğidir. Otomatik seçimde çok az
    örneği olan işaretçi (BosphorusSign22k'de User_3 gibi) train'e sabitlenir;
    aksi halde val ya da test neredeyse boş kalır.
    """
    unique = sorted(set(signers))
    if bool(val_signers) != bool(test_signers):
        raise ValueError("give both --val-signers and --test-signers, or neither")
    if val_signers and test_signers:
        split = {
            "train": [s for s in unique if s not in set(val_signers) | set(test_signers)],
            "val": sorted(set(val_signers)),
            "test": sorted(set(test_signers)),
        }
    else:
        counts = Counter(signers)
        floor = MIN_EVAL_SHARE * float(np.median([counts[s] for s in unique]))
        small = [s for s in unique if counts[s] < floor]
        eligible = [s for s in unique if s not in small]
        split = {name: sorted(map(str, ids)) for name, ids in split_signers(eligible, seed=seed).items()}
        split["train"] = sorted(split["train"] + small)
    _check_split(split, unique)
    return split


def _check_split(split: Mapping[str, Sequence[str]], signers: Sequence[str]) -> None:
    if set(split) != set(SPLIT_NAMES) or not all(split[n] for n in SPLIT_NAMES):
        raise ValueError(f"split needs non-empty {SPLIT_NAMES}")
    listed = [s for name in SPLIT_NAMES for s in split[name]]
    if len(listed) != len(set(listed)):
        raise ValueError("a signer appears in more than one split")
    unknown = set(listed) - set(signers)
    unassigned = set(signers) - set(listed)
    if unknown or unassigned:
        raise ValueError(
            f"split does not match the data: unknown signers {sorted(unknown)}, "
            f"unassigned signers {sorted(unassigned)}"
        )


def split_indices(samples: Sequence[Sample], split: Mapping[str, Sequence[str]]) -> dict[str, list[int]]:
    owner = {s: name for name in SPLIT_NAMES for s in split[name]}
    indices: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for i, sample in enumerate(samples):
        indices[owner[sample.signer_id]].append(i)
    assert_signer_disjoint(indices, [s.signer_id for s in samples])
    return indices


def top_k_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Gerçek sınıfın en yüksek k olasılık içinde olma oranı."""
    k = min(k, probs.shape[1])
    order = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float((order == np.asarray(labels)[:, None]).any(axis=1).mean())


def word_metrics(probs: np.ndarray, labels: np.ndarray, class_names: Sequence[str]) -> dict[str, float]:
    """Sunucudaki gibi: aynı kelimenin varyant olasılıkları toplanıp ölçülür.

    Varyant ayrılmamışsa sonuç sınıf bazındaki değerlerle aynıdır.
    """
    words = list(dict.fromkeys(display_label(n) for n in class_names))
    index = np.array([words.index(display_label(n)) for n in class_names])
    summed = np.stack([probs[:, index == w].sum(axis=1) for w in range(len(words))], axis=1)
    truth = index[np.asarray(labels)]
    pred = summed.argmax(axis=1)
    return {
        "word_top1": top_k_accuracy(summed, truth, 1),
        "word_top5": top_k_accuracy(summed, truth, 5),
        "macro_word_top1": float(np.mean([(pred[truth == w] == w).mean() for w in np.unique(truth)])),
    }


def evaluate_test(
    logits: np.ndarray, labels: np.ndarray, temperature: float, class_names: Sequence[str], ece_bins: int
) -> dict[str, Any]:
    """Test seti metrikleri (kalibre olasılıklarla)."""
    raw = softmax_np(logits)
    cal = softmax_np(logits / temperature)
    pred = cal.argmax(axis=1)
    per_class = {
        name: float((pred[labels == i] == i).mean())
        for i, name in enumerate(class_names)
        if (labels == i).any()
    }
    return {
        "num_test": int(len(labels)),
        "top1": top_k_accuracy(cal, labels, 1),
        "top5": top_k_accuracy(cal, labels, 5),
        "macro_top1": float(np.mean(list(per_class.values()))),
        "ece_before": expected_calibration_error(raw, labels, ece_bins),
        "ece_after": expected_calibration_error(cal, labels, ece_bins),
        "temperature": float(temperature),
        "per_class_top1": per_class,
        "classes_without_test_samples": [n for n in class_names if n not in per_class],
        **word_metrics(cal, labels, class_names),
    }


def evaluate_distorted(
    model: torch.nn.Module,
    variants: Mapping[str, tuple[LandmarkClipDataset, LandmarkClipDataset, int]],
    temperature: float,
    class_names: Sequence[str],
    batch_size: int,
    device: torch.device,
    ece_bins: int,
) -> dict[str, dict[str, Any]]:
    """Bozulmuş val ve test klipleriyle aynı modelin metrikleri."""
    results = {}
    for name, (val_ds, test_ds, changed) in variants.items():
        metrics = {"changed_test_clips": changed}
        for split_name, ds in (("val", val_ds), ("test", test_ds)):
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
            logits, labels = collect_logits(model, loader, device)
            full = evaluate_test(logits, labels, temperature, class_names, ece_bins)
            if split_name == "val":
                metrics.update(val_top1=full["top1"], val_word_top1=full["word_top1"])
            else:
                metrics.update({k: full[k] for k in ("top1", "top5", "word_top1", "ece_after")})
        results[name] = metrics
    return results


def _distorted_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Temiz ve bozulmuş kliplerde doğruluk; bozulmalar distortions.py'dedir."""
    rows = [r for r in rows if "distorted" in r]
    if not rows:
        return []
    lines = [
        "",
        "Held-out clips, clean and distorted to look like live camera input (simulated):",
        "",
        "| Model | Input | Val Word Top-1 | Word Top-1 | Top-1 | ECE (calibrated) | Changed test clips |",
        "|" + "---|" * 7,
    ]
    for r in rows:
        inputs = {"clean": {**r, "changed_test_clips": 0}, **r["distorted"]}
        for name, m in inputs.items():
            lines.append(
                f"| {r['arch']} | {name} | {m['val_word_top1']:.4f} | {m['word_top1']:.4f} | "
                f"{m['top1']:.4f} | {m['ece_after']:.4f} | {m['changed_test_clips']} |"
            )
    return lines


def _fingerprint(samples: Sequence[Sample], split: Mapping[str, Sequence[str]], extra: Mapping[str, Any]) -> str:
    """Karşılaştırılabilir koşuların aynı veriyi kullandığını gösteren özet."""
    payload = {
        "samples": sorted([s.sample_id, s.label, s.signer_id] for s in samples),
        "split": {k: list(v) for k, v in split.items()},
        **extra,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_comparison(out: Path, fingerprint: str, log: Any = print) -> list[dict[str, Any]]:
    """Aynı veri ve bölmeyle yapılmış koşuları tek tabloda toplar."""
    rows = []
    for arch in ARCHITECTURES:
        path = out / arch / "test_metrics.json"
        if not path.is_file():
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics.get("fingerprint") != fingerprint:
            log(f"note: {arch} was run with different data or settings; left out of the comparison")
            continue
        rows.append(metrics)
    lines = [
        "| Model | Val Top-1 | Top-1 | Top-5 | Macro Top-1 | Val Word Top-1 | Word Top-1 | Word Top-5 | ECE (raw) | ECE (calibrated) | Temperature | Parameters | Best epoch | Train seconds |",
        "|" + "---|" * 14,
    ]
    for r in rows:
        temperature = f"{r['temperature']:.4f}" + ("" if r["temperature_fitted"] else " (not fitted)")
        lines.append(
            f"| {r['arch']} | {r['val_top1']:.4f} | {r['top1']:.4f} | {r['top5']:.4f} | {r['macro_top1']:.4f} | "
            # Bu sütunlardan önce yazılmış sonuç dosyalarında değer yoktur.
            + "".join(f"{r[k]:.4f} | " if k in r else "- | " for k in ("val_word_top1", "word_top1", "word_top5"))
            + f"{r['ece_before']:.4f} | {r['ece_after']:.4f} | {temperature} | {r['num_parameters']} | "
            f"{r['best_epoch']} | {r['train_seconds']:.1f} |"
        )
    lines += _distorted_table(rows)
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(out / "comparison.json", rows)
    return rows


def run(
    manifest: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    archs: Sequence[str] = ARCHITECTURES,
    seed: int = 42,
    model_options: Mapping[str, Any] | None = None,
    train_options: Mapping[str, Any] | None = None,
    augment_options: Mapping[str, Any] | None = None,
    augment: bool = True,
    trim: str = "none",
    trim_multi: str = "longest",
    val_signers: Sequence[str] | None = None,
    test_signers: Sequence[str] | None = None,
    split_file: str | Path | None = None,
    allow_missing: bool = False,
    allow_icloud: bool = False,
    log: Any = print,
) -> list[dict[str, Any]]:
    """Seçilen mimarileri eğitir, test eder ve karşılaştırma satırlarını döner."""
    out = check_output_dir(out_dir, allow_icloud=allow_icloud)
    manifest = Path(manifest)
    data = load_clips(read_manifest(manifest), data_dir, trim, trim_multi, allow_missing)
    samples = data.samples
    # Sınıf sırası bütün manifestten ve ada göre belirlenir: iki koşuda aynıdır.
    class_names = sorted({s.label for s in samples})
    class_index = {name: i for i, name in enumerate(class_names)}
    signers = [s.signer_id for s in samples]

    if split_file is not None:
        if val_signers or test_signers:
            raise ValueError("--split-file cannot be combined with --val-signers/--test-signers")
        split = json.loads(Path(split_file).read_text(encoding="utf-8"))["signers"]
        _check_split(split, sorted(set(signers)))
    else:
        split = make_split(signers, seed, val_signers, test_signers)
    indices = split_indices(samples, split)

    labels = [class_index[s.label] for s in samples]
    untrained = sorted(set(class_names) - {samples[i].label for i in indices["train"]})
    if untrained:
        raise ValueError(f"classes without any training sample: {untrained}")

    train_options = {**(train_options or {}), "seed": seed}
    train_cfg = TrainConfig(**train_options)
    augment_cfg = AugmentConfig(**(augment_options or {})) if augment else None
    model_options = dict(model_options or {})
    model_options.pop("arch", None)
    model_options["num_classes"] = len(class_names)

    max_frames = model_options.get("max_frames", ModelConfig.max_frames)
    # Tabloya yalnızca aynı veri ve aynı ayarlarla yapılan koşular girer.
    # Cihaz sonucu tanımlayan bir ayar sayılmaz.
    fingerprint = _fingerprint(
        samples,
        split,
        {
            "seed": seed,
            "trim": data.report["trim"],
            "trim_multi": data.report["trim_multi"],
            "segmenter_config": data.report["segmenter_config"],
            "max_frames": max_frames,
            "train": {k: v for k, v in train_cfg.to_dict().items() if k not in ("device", "num_workers")},
            "augment": asdict(augment_cfg) if augment_cfg else None,
        },
    )
    out.mkdir(parents=True, exist_ok=True)
    split_path = out / "split.json"
    split_record = {"seed": seed, "signers": split, "num_samples": {n: len(indices[n]) for n in SPLIT_NAMES}}
    if split_path.is_file():
        previous = json.loads(split_path.read_text(encoding="utf-8"))["signers"]
        if previous != split:
            raise ValueError(f"{split_path} holds a different split; use another --out-dir or --split-file")
    _write_json(split_path, split_record)

    def subset(name: str, aug: AugmentConfig | None) -> LandmarkClipDataset:
        return LandmarkClipDataset(
            [data.clips[i] for i in indices[name]],
            [labels[i] for i in indices[name]],
            augment=aug,
            seed=seed,
            max_frames=max_frames,
        )

    log(
        f"{len(samples)} samples, {len(class_names)} classes, signers "
        + ", ".join(f"{n}={'/'.join(split[n])}" for n in SPLIT_NAMES)
    )
    if len(split["test"]) == 1:
        log("note: the test set has a single signer; treat test numbers as a rough estimate")

    # Bozulmuş klipler bir kez üretilir; iki mimari aynı girdiyi görür.
    variants = {}
    for name in DISTORTIONS:
        parts = {}
        for part in ("val", "test"):
            clips, changed = distort_clips([data.clips[i] for i in indices[part]], name, seed)
            ds = LandmarkClipDataset(clips, [labels[i] for i in indices[part]], max_frames=max_frames)
            parts[part] = (ds, changed)
        variants[name] = (parts["val"][0], parts["test"][0], parts["test"][1])

    for arch in archs:
        model_cfg = ModelConfig(arch=arch, **model_options)
        arch_dir = out / arch
        # Eski test sonucu, yarıda kalan yeni bir koşunun yanında kalmamalı.
        (arch_dir / "test_metrics.json").unlink(missing_ok=True)
        _write_json(
            arch_dir / "run_config.json",
            {
                "model": model_cfg.to_dict(),
                "train": train_cfg.to_dict(),
                "augment": asdict(augment_cfg) if augment_cfg else None,
                "data": data.report,
                "contract_version": CONTRACT_VERSION,
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "split": split_record,
                "fingerprint": fingerprint,
            },
        )
        val_ds = subset("val", None)
        result = train(
            model_cfg,
            train_cfg,
            subset("train", augment_cfg),
            val_ds,
            class_names,
            arch_dir,
            experiment_name=arch,
        )

        # Test seti eğitimden ve kalibrasyondan sonra, bir kez ölçülür.
        device = select_device(train_cfg.device)
        checkpoint = load_checkpoint(result.checkpoint_path)
        model = build_model(model_cfg)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        loaders = {
            name: DataLoader(ds, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate_fn)
            for name, ds in (("val", val_ds), ("test", subset("test", None)))
        }
        val_logits, val_labels = collect_logits(model, loaders["val"], device)
        test_logits, test_labels = collect_logits(model, loaders["test"], device)
        np.savez_compressed(
            arch_dir / "predictions.npz",
            val_logits=val_logits,
            val_labels=val_labels,
            test_logits=test_logits,
            test_labels=test_labels,
        )
        summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
        metrics = {
            "arch": arch,
            "fingerprint": fingerprint,
            "seed": seed,
            "num_parameters": count_parameters(model),
            "best_epoch": result.best_epoch,
            # Model ve kırpma seçimi test sonucuna bakmadan buradan yapılır.
            "val_top1": top_k_accuracy(softmax_np(val_logits), val_labels, 1),
            "val_word_top1": word_metrics(
                softmax_np(val_logits / result.temperature), val_labels, class_names
            )["word_top1"],
            "val_errors": int(result.metrics["val_errors"]),
            "temperature_fitted": bool(result.metrics["temperature_fitted"]),
            "train_seconds": summary["total_seconds"],
            **evaluate_test(test_logits, test_labels, result.temperature, class_names, train_cfg.ece_bins),
            "distorted": evaluate_distorted(
                model,
                variants,
                result.temperature,
                class_names,
                train_cfg.batch_size,
                device,
                train_cfg.ece_bins,
            ),
        }
        _write_json(arch_dir / "test_metrics.json", metrics)
        if not metrics["temperature_fitted"]:
            log(f"warning: {arch}: confidence is NOT calibrated (no validation errors or calibration off)")
        log(f"{arch}: top1={metrics['top1']:.4f} top5={metrics['top5']:.4f} ece={metrics['ece_after']:.4f}")

    return write_comparison(out, fingerprint, log)


def _read_config(path: Path | None) -> dict[str, dict[str, Any]]:
    """--config JSON dosyası: {"model": {...}, "train": {...}, "augment": {...}}."""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - set(CONFIG_SECTIONS)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare sign recognition models")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path, help="folder with <sample_id>.npz files")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--arch", choices=(*ARCHITECTURES, "both"), default="both")
    parser.add_argument("--config", type=Path, help="JSON with optional model/train/augment sections")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda or mps")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--live-augment",
        action="store_true",
        help="also augment with a missing idle hand, a narrow frame and low frame rates",
    )
    parser.add_argument(
        "--mirror-augment",
        action="store_true",
        help="also augment training clips with their mirror image (other hand)",
    )
    parser.add_argument("--trim", choices=TRIM_MODES, default="none", help="'live' cuts clips like the live server")
    parser.add_argument("--trim-multi", choices=MULTI_POLICIES, default="longest")
    parser.add_argument("--val-signers", nargs="+")
    parser.add_argument("--test-signers", nargs="+")
    parser.add_argument("--split-file", type=Path, help="reuse the split.json of an earlier run")
    parser.add_argument("--allow-missing", action="store_true", help="train even if some .npz files are missing")
    parser.add_argument("--allow-icloud", action="store_true")
    args = parser.parse_args(argv)

    try:
        config = _read_config(args.config)
        augment_options = dict(config.get("augment") or {})
        if args.live_augment:
            if args.no_augment:
                raise ValueError("--live-augment cannot be combined with --no-augment")
            augment_options = {**LIVE_AUGMENT, **augment_options}
        if args.mirror_augment:
            if args.no_augment:
                raise ValueError("--mirror-augment cannot be combined with --no-augment")
            augment_options = {**MIRROR_AUGMENT, **augment_options}
        train_options = dict(config.get("train") or {})
        for key in ("epochs", "batch_size", "lr", "patience", "device"):
            value = getattr(args, key)
            if value is not None:
                train_options[key] = value
        rows = run(
            args.manifest,
            args.data_dir,
            args.out_dir,
            archs=ARCHITECTURES if args.arch == "both" else (args.arch,),
            seed=args.seed,
            model_options=config.get("model"),
            train_options=train_options,
            augment_options=augment_options,
            augment=not args.no_augment,
            trim=args.trim,
            trim_multi=args.trim_multi,
            val_signers=args.val_signers,
            test_signers=args.test_signers,
            split_file=args.split_file,
            allow_missing=args.allow_missing,
            allow_icloud=args.allow_icloud,
        )
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(rows)} run(s) in {Path(args.out_dir) / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
