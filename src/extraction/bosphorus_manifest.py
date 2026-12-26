"""BosphorusSign22k için toplu çıkarım manifesti üretir.

Girdi: veri setinin örnek CSV'si, sınıf CSV'si ve senaryo sınıf listesi.
Çıktı: src/extraction/batch.py'nin okuduğu
``video_path,label,signer_id,sample_id`` sütunlu CSV.

    sample_id = <ClassID>_<UserID>_<RepeatID>   (örn. 0004_User_2_001)
    signer_id = UserID
    label     = senaryo listesindeki label_tr (Türkçe görünen ad);
                varyant birleştirme kapalıysa <label_tr>_<ClassID>

Veri seti lisansı dağıtımı yasaklar: CSV'ler, videolar ve üretilen manifest
depo ve iCloud dışında tutulur.

Video yolu iki şekilde bulunur:
    --video-dir       videolar taranır; sınıf, işaretçi ve tekrar numarası
                      dosya yolundan okunur (arşivin iç düzeni doğrulanmadı,
                      bu yüzden sabit bir düzen varsayılmaz).
    --path-template   ör. "{user_id}/{class_id}_{repeat_id}.mp4"

Kullanım:

    python -m src.extraction.bosphorus_manifest \\
        --samples-csv BosphorusSign22k.csv \\
        --classes-csv BosphorusSign22k_classes.csv \\
        --scenario-csv scenario_class_draft.csv \\
        --video-dir ~/elci-videos --out ~/elci-videos/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Sequence

from src.extraction.batch import MANIFEST_COLUMNS, VIDEO_EXTENSIONS, check_output_dir
from src.variants import display_label, variant_label

SAMPLE_COLUMNS = ("SubsetID", "ClassID", "ClassName_tr", "ClassName_eng", "UserID", "RepeatID")
CLASS_COLUMNS = ("SubsetID", "ClassID", "ClassName_tr", "ClassName_eng")
SCENARIO_COLUMNS = ("scenario", "label_tr", "class_ids")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_USER_RE = re.compile(r"User_(\d+)")
_CLASS_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")
_REPEAT_RE = re.compile(r"(?<!\d)\d{3}(?!\d)")

PathKey = tuple[str, str, str]


class ManifestError(ValueError):
    """Girdi dosyaları tutarsız veya seçim geçersiz."""


@dataclass(frozen=True)
class Row:
    """Seçilen tek bir veri seti örneği."""

    class_id: str
    signer_id: str
    repeat_id: str
    label: str

    @property
    def sample_id(self) -> str:
        return f"{self.class_id}_{self.signer_id}_{self.repeat_id}"

    @property
    def key(self) -> PathKey:
        return (self.class_id, self.signer_id, self.repeat_id)


def _read_csv(path: str | Path, required: Sequence[str]) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError(f"{Path(path).name}: missing columns {', '.join(missing)}")
        return [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]


def _class_labels(
    scenario_rows: Iterable[dict[str, str]], merge_variants: bool
) -> dict[str, str]:
    """class_id -> çıktı etiketi."""
    turkish: dict[str, str] = {}
    for row in scenario_rows:
        for class_id in row["class_ids"].split():
            if turkish.setdefault(class_id, row["label_tr"]) != row["label_tr"]:
                raise ManifestError(
                    f"class {class_id} has two labels: {turkish[class_id]!r} and {row['label_tr']!r}"
                )
    if merge_variants:
        return turkish
    variants: dict[str, int] = {}
    for label in turkish.values():
        variants[label] = variants.get(label, 0) + 1
    return {c: f"{label}_{c}" if variants[label] > 1 else label for c, label in turkish.items()}


def select_rows(
    samples_csv: str | Path,
    classes_csv: str | Path,
    scenario_csv: str | Path,
    *,
    merge_variants: bool = True,
    scenario: str | None = None,
    labels: Sequence[str] | None = None,
) -> list[Row]:
    """Senaryo listesindeki sınıfların örneklerini döndürür (sample_id sıralı).

    labels, senaryo listesindeki label_tr değerleridir.
    """
    samples = _read_csv(samples_csv, SAMPLE_COLUMNS)
    known = {r["ClassID"] for r in _read_csv(classes_csv, CLASS_COLUMNS)}
    listed = _read_csv(scenario_csv, SCENARIO_COLUMNS)

    if scenario is not None:
        listed = [r for r in listed if r["scenario"] == scenario]
        if not listed:
            raise ManifestError(f"unknown scenario: {scenario!r}")
    if labels:
        unknown = sorted(set(labels) - {r["label_tr"] for r in listed})
        if unknown:
            raise ManifestError(f"labels not in the scenario list: {', '.join(unknown)}")
        listed = [r for r in listed if r["label_tr"] in set(labels)]

    class_labels = _class_labels(listed, merge_variants)
    sampled = {r["ClassID"] for r in samples}
    bad = sorted(set(class_labels) - (known & sampled))
    if bad:
        raise ManifestError(f"class ids missing from the dataset CSVs: {', '.join(bad)}")

    rows: dict[str, Row] = {}
    for record in samples:
        label = class_labels.get(record["ClassID"])
        if label is None:
            continue
        row = Row(record["ClassID"], record["UserID"], record["RepeatID"], label)
        if row.sample_id in rows:
            raise ManifestError(f"duplicate sample in the samples CSV: {row.sample_id}")
        rows[row.sample_id] = row
    return [rows[k] for k in sorted(rows)]


def _read_groups(path: str | Path) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Grup dosyası -> (class_id -> (kelime, model etiketi), ayrılan kelimeler)."""
    groups: dict[str, tuple[str, str]] = {}
    words: set[str] = set()
    for row in _read_csv(path, ("label_tr", "class_ids")):
        word, ids = row["label_tr"], row["class_ids"].split()
        if not word or not ids:
            raise ManifestError(f"{Path(path).name}: empty label_tr or class_ids")
        words.add(word)
        for class_id in ids:
            if class_id in groups:
                raise ManifestError(f"class {class_id} is in two groups")
            groups[class_id] = (word, variant_label(word, min(ids)))
    return groups, words


def apply_variant_groups(
    manifest: str | Path, groups_csv: str | Path, out: str | Path
) -> int:
    """Ayrı tutulacak varyantları manifestte yeniden etiketler; değişen satır sayısı.

    groups_csv sütunları label_tr,class_ids: her satır ayrı bir model sınıfıdır.
    Dosyada olmayan kelimeler birleşik kalır. Videolar yeniden işlenmez, çünkü
    eğitim etiketi manifestten alır.
    """
    groups, words = _read_groups(groups_csv)
    rows = _read_csv(manifest, MANIFEST_COLUMNS)
    changed = 0
    for row in rows:
        class_id = row["sample_id"].split("_", 1)[0]
        word = display_label(row["label"])
        if class_id in groups:
            expected, label = groups[class_id]
            if word != expected:
                raise ManifestError(
                    f"class {class_id} is {word!r} in the manifest, {expected!r} in the groups file"
                )
            changed += row["label"] != label
            row["label"] = label
        elif word in words:
            raise ManifestError(f"class {class_id} of {word!r} is in no group")
    with Path(out).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return changed


def path_key(path: str, class_ids: Collection[str]) -> PathKey | None:
    """Dosya yolundan (class_id, user_id, repeat_id) okur.

    Yolda tam olarak bir işaretçi, bir dört haneli sınıf numarası ve bir üç
    haneli tekrar numarası yoksa tahmin yapmadan None döner.
    """
    stem = str(Path(path).with_suffix(""))
    users = set(_USER_RE.findall(stem))
    rest = _USER_RE.sub(" ", stem)
    classes = set(_CLASS_RE.findall(rest))
    repeats = set(_REPEAT_RE.findall(rest))
    if len(users) != 1 or len(classes) != 1 or len(repeats) != 1:
        return None
    class_id = classes.pop()
    if class_id not in class_ids:
        return None
    return (class_id, f"User_{users.pop()}", repeats.pop())


def match_videos(rows: Sequence[Row], paths: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """Örnekleri video yollarıyla eşler: (sample_id -> yol, sorunlar)."""
    class_ids = {r.class_id for r in rows}
    found: dict[PathKey, list[str]] = {}
    for path in paths:
        key = path_key(path, class_ids)
        if key is not None:
            found.setdefault(key, []).append(path)

    matched: dict[str, str] = {}
    problems: list[str] = []
    missing = [r for r in rows if r.key not in found]
    for row in rows:
        candidates = found.get(row.key, [])
        if len(candidates) == 1:
            matched[row.sample_id] = candidates[0]
        elif candidates:
            problems.append(f"{row.sample_id}: {len(candidates)} files match")
    if missing:
        problems.append(f"{len(missing)} samples have no file, first: {missing[0].sample_id}")
    return matched, problems


def scan_videos(video_dir: str | Path) -> list[str]:
    """Klasördeki videoların klasöre göre yolları."""
    root = Path(video_dir)
    if not root.is_dir():
        raise ManifestError(f"not a directory: {root}")
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".") and p.is_file()
    )


def write_manifest(out: str | Path, rows: Sequence[Row], paths: dict[str, str]) -> None:
    """Yolu bulunan örnekleri manifest CSV'sine yazar."""
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(MANIFEST_COLUMNS)
        for row in rows:
            if row.sample_id in paths:
                writer.writerow((paths[row.sample_id], row.label, row.signer_id, row.sample_id))


def summarize(rows: Sequence[Row]) -> dict[str, Any]:
    """Sınıf, örnek ve işaretçi sayıları (rapor için)."""
    per_label: dict[str, list[Row]] = {}
    for row in rows:
        per_label.setdefault(row.label, []).append(row)
    return {
        "labels": len(per_label),
        "classes": len({r.class_id for r in rows}),
        "samples": len(rows),
        "signers": len({r.signer_id for r in rows}),
        "per_label": {
            label: {"samples": len(group), "signers": len({r.signer_id for r in group})}
            for label, group in sorted(per_label.items())
        },
    }


def check_manifest_path(out: str | Path) -> Path:
    """Manifest veri seti satırları içerir: depoya ve iCloud'a yazılmaz."""
    path = Path(out).expanduser().resolve()
    if path.is_relative_to(_REPO_ROOT):
        raise ManifestError(f"refusing to write dataset rows inside the repository: {path}")
    check_output_dir(path.parent)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a BosphorusSign22k extraction manifest")
    parser.add_argument("--samples-csv", required=True, type=Path)
    parser.add_argument("--classes-csv", required=True, type=Path)
    parser.add_argument("--scenario-csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-dir", type=Path, help="match files found under this folder")
    source.add_argument("--path-template", help="e.g. '{user_id}/{class_id}_{repeat_id}.mp4'")
    parser.add_argument("--scenario", help="keep one scenario only")
    parser.add_argument("--labels", help="comma separated label_tr values to keep")
    parser.add_argument("--no-merge-variants", action="store_true", help="keep _2/_3 classes apart")
    parser.add_argument("--allow-missing", action="store_true", help="skip samples without one file")
    args = parser.parse_args(argv)

    try:
        out = check_manifest_path(args.out)
        rows = select_rows(
            args.samples_csv,
            args.classes_csv,
            args.scenario_csv,
            merge_variants=not args.no_merge_variants,
            scenario=args.scenario,
            labels=[x.strip() for x in args.labels.split(",") if x.strip()] if args.labels else None,
        )
        problems: list[str] = []
        if args.path_template:
            paths = {
                r.sample_id: args.path_template.format(
                    class_id=r.class_id, user_id=r.signer_id, repeat_id=r.repeat_id
                )
                for r in rows
            }
        else:
            found, problems = match_videos(rows, scan_videos(args.video_dir))
            # Manifest başka klasörde olabilir; yollar mutlak yazılır.
            root = args.video_dir.expanduser().resolve()
            paths = {k: str(root / v) for k, v in found.items()}
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for problem in problems:
        print(f"warning: {problem}", file=sys.stderr)
    if problems and not args.allow_missing:
        print("error: not every sample has exactly one video (--allow-missing skips them)", file=sys.stderr)
        return 1

    write_manifest(out, rows, paths)
    print(json.dumps(summarize([r for r in rows if r.sample_id in paths]), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
