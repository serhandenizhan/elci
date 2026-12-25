"""Toplu video -> .npz landmark çıkarım hattı.

Bir manifest (CSV/JSON) veya video klasöründen her örnek için tek bir
sıkıştırılmış .npz dosyası üretir. Çıktılar repoya girmez (data/ gitignore).

.npz içeriği (allow_pickle gerekmez):

    landmarks       (T, 55, 3) float32   HAM landmark (normalize edilmemiş)
    mask            (T, 55)    bool      nokta tespit edildi mi
    timestamps_ms   (T,)       int64
    aspect_ratio    ()         float64   video yüksekliği / genişliği (H / W)
    label, signer_id, sample_id          metin (0 boyutlu)
    contract_version, model_variant      metin (0 boyutlu)

Landmark'lar bilerek ham saklanır: normalizasyon (src/preprocessing/normalize.py)
yükleme anında uygulanır; böylece normalizasyon değişirse videoları yeniden
işlemek gerekmez. load_normalized() bu adımı yapar.

Kullanım:

    python -m src.extraction.batch --manifest data/manifest.csv \\
        --out-dir data/landmarks --hand-model H.task --pose-model P.task

Manifest sütunları: video_path, label, signer_id, sample_id. Göreli
video_path, manifest dosyasının (veya --video-root'un) klasörüne göredir.
Klasör modunda (--video-dir) sample_id dosya adından, label ise (varsa)
videonun hemen üstündeki alt klasör adından gelir; signer_id boş kalır.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from src.preprocessing.normalize import normalize_sequence
from src.preprocessing.schema import (
    CONTRACT_VERSION,
    NUM_COORDS,
    NUM_LANDMARKS,
    NUM_POSE,
    payload_to_arrays,
)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MANIFEST_COLUMNS = ("video_path", "label", "signer_id", "sample_id")
# sample_id dosya adı olur; yol atlatma (../) ve gizli dosya engellenir.
_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ICLOUD_MARKER = "Mobile Documents/com~apple~CloudDocs"
_HAND_SLICE = slice(NUM_POSE, NUM_LANDMARKS)


class VideoExtractor(Protocol):
    """Toplu hattın ihtiyaç duyduğu en küçük çıkarıcı arayüzü."""

    def extract_video(self, video_path: str | Path) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class Sample:
    """Manifest satırı."""

    video_path: Path
    label: str
    signer_id: str
    sample_id: str

    def __post_init__(self) -> None:
        # Doğrudan oluşturmada da yol atlatma (../) ve gizli dosya engellenir.
        if not isinstance(self.sample_id, str) or not _SAMPLE_ID_RE.match(self.sample_id):
            raise ValueError(f"invalid sample_id: {self.sample_id!r}")


# --- Manifest ve klasör okuma ---------------------------------------------

def _make_sample(row: Mapping[str, Any], base: Path) -> Sample:
    video = str(row.get("video_path", "") or "").strip()
    sample_id = str(row.get("sample_id", "") or "").strip()
    if not video:
        raise ValueError("manifest row without video_path")
    if not sample_id:
        sample_id = Path(video).stem
    if not _SAMPLE_ID_RE.match(sample_id):
        raise ValueError(f"invalid sample_id: {sample_id!r}")
    path = Path(video)
    if not path.is_absolute():
        path = base / path
    return Sample(
        video_path=path,
        label=str(row.get("label", "") or "").strip(),
        signer_id=str(row.get("signer_id", "") or "").strip(),
        sample_id=sample_id,
    )


def _check_unique(samples: Sequence[Sample]) -> list[Sample]:
    seen: set[str] = set()
    for s in samples:
        if s.sample_id in seen:
            raise ValueError(f"duplicate sample_id: {s.sample_id!r}")
        seen.add(s.sample_id)
    return list(samples)


def read_manifest(manifest_path: str | Path, video_root: str | Path | None = None) -> list[Sample]:
    """CSV veya JSON (nesne listesi) manifestini okur."""
    path = Path(manifest_path)
    base = Path(video_root) if video_root is not None else path.parent
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError("JSON manifest must be a list of objects")
    else:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "video_path" not in reader.fieldnames:
                raise ValueError("CSV manifest must have a 'video_path' column")
            rows = list(reader)
    return _check_unique([_make_sample(r, base) for r in rows])


def scan_video_dir(video_dir: str | Path) -> list[Sample]:
    """Klasördeki videoları (alt klasörler dahil) örneklere çevirir."""
    root = Path(video_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    samples = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and not path.name.startswith("."):
            label = path.parent.name if path.parent != root else ""
            samples.append(
                _make_sample({"video_path": str(path), "label": label, "sample_id": path.stem}, root)
            )
    return _check_unique(samples)


# --- iCloud koruması ---------------------------------------------------------

def check_output_dir(out_dir: str | Path, allow_icloud: bool = False) -> Path:
    """Çıktı klasörünü doğrular; iCloud Drive içindeyse reddeder.

    iCloud Drive içinde ve yolunda ".nosync" ile biten bir klasör yoksa ValueError verir
    (binlerce küçük .npz iCloud senkronunu şişirir). allow_icloud=True ile
    aşılır. Sembolik bağlantılar çözülerek denetlenir.
    """
    path = Path(out_dir).expanduser().resolve()
    as_text = path.as_posix()
    if not allow_icloud and _ICLOUD_MARKER in as_text and not any(p.endswith(".nosync") for p in path.parts):
        raise ValueError(
            f"output directory is inside iCloud Drive: {path}. "
            "Use a path containing '.nosync' (e.g. data.nosync/landmarks), "
            "a folder outside iCloud, or pass --allow-icloud."
        )
    return path


# --- .npz yazma / okuma ------------------------------------------------------

def _payloads_to_sample_arrays(payloads: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    if not payloads:
        raise ValueError("no frames decoded")
    t = len(payloads)
    landmarks = np.zeros((t, NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    mask = np.zeros((t, NUM_LANDMARKS), dtype=bool)
    timestamps = np.zeros(t, dtype=np.int64)
    aspect = 1.0
    for i, payload in enumerate(payloads):
        frame = payload_to_arrays(payload)
        landmarks[i] = frame.landmarks
        mask[i] = frame.mask
        timestamps[i] = frame.ts
        if i == 0:
            # En-boy oranı video boyunca sabittir; ilk kareden alınır.
            aspect = float(frame.aspect_ratio)
    return {
        "landmarks": landmarks,
        "mask": mask,
        "timestamps_ms": timestamps,
        "aspect_ratio": np.asarray(aspect, dtype=np.float64),
    }


def write_sample_npz(
    out_path: Path, sample: Sample, payloads: Sequence[Mapping[str, Any]], model_variant: str
) -> None:
    """Örneği atomik olarak yazar (yarım dosya kalmaz)."""
    arrays = _payloads_to_sample_arrays(payloads)
    tmp = out_path.with_name(f".tmp-{os.getpid()}-{out_path.name}")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                **arrays,
                label=np.asarray(sample.label),
                signer_id=np.asarray(sample.signer_id),
                sample_id=np.asarray(sample.sample_id),
                contract_version=np.asarray(CONTRACT_VERSION),
                model_variant=np.asarray(model_variant),
            )
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_sample(path: str | Path) -> dict[str, Any]:
    """Bir .npz örneğini sözlüğe okur (metinler str, aspect_ratio float)."""
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {k: data[k] for k in data.files}
    for key in ("label", "signer_id", "sample_id", "contract_version", "model_variant"):
        out[key] = str(out[key])
    out["aspect_ratio"] = float(out["aspect_ratio"])
    return out


def load_normalized(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Örneği yükler ve sözleşmedeki normalizasyonu uygular.

    Dönüş: normalize (T, 55, 3) float32, çıktı maskesi (T, 55) bool.
    """
    data = load_sample(path)
    norm, mask = normalize_sequence(
        data["landmarks"].astype(np.float64), data["mask"], data["aspect_ratio"]
    )
    return norm.astype(np.float32), mask


def _sample_stats(path: Path) -> tuple[int, int]:
    """Kaydedilmiş örnekten (kare sayısı, el görülen kare sayısı) verir."""
    with np.load(path, allow_pickle=False) as data:
        mask = data["mask"]
        landmarks = data["landmarks"]
        if (
            mask.ndim != 2
            or mask.shape[1] != NUM_LANDMARKS
            or landmarks.shape[1:] != (NUM_LANDMARKS, NUM_COORDS)
            or landmarks.shape[0] != mask.shape[0]
        ):
            raise ValueError("unexpected .npz layout")
        if not np.isfinite(float(data["aspect_ratio"])):
            raise ValueError("invalid aspect_ratio")
        # Dosya gerçekten okunabilir mi diye zaman damgaları da yüklenir.
        data["timestamps_ms"]
        return int(mask.shape[0]), int(mask[:, _HAND_SLICE].any(axis=1).sum())


# --- Toplu çalıştırma --------------------------------------------------------

def run_batch(
    samples: Sequence[Sample],
    out_dir: str | Path,
    extractor: VideoExtractor,
    *,
    model_variant: str = "unknown",
    overwrite: bool = False,
    allow_icloud: bool = False,
    model_sha256: Mapping[str, str] | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Örnekleri sırayla işler; özeti döndürür ve summary.json'a yazar.

    - Hedef .npz varsa ve okunabiliyorsa atlanır (overwrite=False).
    - Tek bir örneğin hatası batch'i durdurmaz; failed.jsonl'e yazılır.
    - failed.jsonl her çalıştırmada sıfırlanır: yalnızca o koşunun hataları.
    """
    out = check_output_dir(out_dir, allow_icloud=allow_icloud)
    out.mkdir(parents=True, exist_ok=True)
    failed_path = out / "failed.jsonl"

    succeeded = skipped = failed = 0
    total_frames = hand_frames = counted = 0

    with failed_path.open("w", encoding="utf-8") as failed_fh:
        for n, sample in enumerate(samples, 1):
            target = out / f"{sample.sample_id}.npz"
            status = "failed"
            try:
                if target.exists() and not overwrite:
                    try:
                        frames, hands = _sample_stats(target)
                        status = "skipped"
                    except Exception:
                        status = "redo"  # bozuk önceki çıktı: yeniden çıkar
                if status != "skipped":
                    if not sample.video_path.is_file():
                        raise FileNotFoundError(f"video not found: {sample.video_path}")
                    payloads = extractor.extract_video(sample.video_path)
                    write_sample_npz(target, sample, payloads, model_variant)
                    frames, hands = _sample_stats(target)
                    status = "succeeded"
            except Exception as exc:  # noqa: BLE001 - tek örnek batch'i düşürmemeli
                failed += 1
                record = {
                    "sample_id": sample.sample_id,
                    "video_path": str(sample.video_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                failed_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                failed_fh.flush()
                log(f"[{n}/{len(samples)}] FAILED {sample.sample_id}: {exc}")
                continue

            if status == "skipped":
                skipped += 1
            else:
                succeeded += 1
            total_frames += frames
            hand_frames += hands
            counted += 1
            log(f"[{n}/{len(samples)}] {status} {sample.sample_id} ({frames} frames)")

    summary: dict[str, Any] = {
        "total": len(samples),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "mean_frames": (total_frames / counted) if counted else 0.0,
        # Kareler arasında en az bir elin tespit edildiği karelerin oranı.
        "hand_detection_rate": (hand_frames / total_frames) if total_frames else 0.0,
        "contract_version": CONTRACT_VERSION,
        "model_variant": model_variant,
    }
    if model_sha256:
        summary["model_sha256"] = dict(model_sha256)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# --- Komut satırı -------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch MediaPipe landmark extraction to .npz")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="CSV or JSON manifest")
    source.add_argument("--video-dir", type=Path, help="folder of videos (recursive)")
    parser.add_argument("--video-root", type=Path, help="base folder for relative manifest paths")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--hand-model", required=True, type=Path)
    parser.add_argument("--pose-model", required=True, type=Path)
    parser.add_argument("--mirrored", action="store_true", help="videos are mirrored (selfie); flipped before inference")
    parser.add_argument("--overwrite", action="store_true", help="re-extract existing .npz files")
    parser.add_argument("--allow-icloud", action="store_true", help="allow an output folder inside iCloud Drive")
    args = parser.parse_args(argv)

    # Çıktı yolu, ağır bağımlılıklar ve modeller yüklenmeden önce denetlenir.
    try:
        check_output_dir(args.out_dir, allow_icloud=args.allow_icloud)
        samples = (
            read_manifest(args.manifest, args.video_root)
            if args.manifest
            else scan_video_dir(args.video_dir)
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from src.extraction.mediapipe_extractor import ExtractorConfig, MediaPipeExtractor

    config = ExtractorConfig(
        hand_model_path=args.hand_model,
        pose_model_path=args.pose_model,
        input_is_mirrored=args.mirrored,
    )
    with MediaPipeExtractor(config) as extractor:
        summary = run_batch(
            samples,
            args.out_dir,
            extractor,
            model_variant=extractor.model_variant,
            overwrite=args.overwrite,
            allow_icloud=args.allow_icloud,
            model_sha256=extractor.model_fingerprint(),
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
