"""Küçük çıkarım denemesi: arşivden yalnızca gereken videoları alır ve işler.

videos.tar.gz (yaklaşık 68 GiB) diske indirilmez; akış olarak okunur, yalnızca
seçilen örneklerin videoları yazılır ve landmark'lar kırpılmadan .npz olarak
kaydedilir. Not defteri (notebooks/bosphorus_pilot_extraction.ipynb) Drive
kimlik doğrulamasını yapar; hesaplama burada kalır ve testlidir.

Arşivin iç klasör düzeni doğrulanmadı: sınıf, işaretçi ve tekrar numarası
dosya yolundan okunur (bosphorus_manifest.path_key). İlk videolarda hiçbiri
okunamazsa örnek yollarla birlikte erken durulur.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Collection, Sequence

from src.extraction.batch import VIDEO_EXTENSIONS, Sample, VideoExtractor, run_batch
from src.extraction.bosphorus_manifest import Row, path_key, summarize, write_manifest


class PilotError(RuntimeError):
    """Deneme hattı devam edemez."""


# --- Kopan bağlantıdan devam eden akış --------------------------------------

class ResumableStream:
    """open_at(offset) ile açılan akışı, koparsa kaldığı bayttan sürdürür."""

    def __init__(
        self,
        open_at: Callable[[int], Any],
        total: int,
        *,
        retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.open_at, self.total, self.retries, self.sleep = open_at, total, retries, sleep
        self.offset = 0
        self._response: Any = None

    def read(self, size: int = 1 << 20) -> bytes:
        failures = 0
        last_error: Exception | None = None
        while self.offset < self.total:
            try:
                if self._response is None:
                    self._response = self.open_at(self.offset)
                chunk = self._response.read(size)
            except PilotError:
                raise  # kalıcı hata (izin, kota): yeniden denemek anlamsız
            except Exception as exc:  # noqa: BLE001 - ağ hataları çeşitlidir
                chunk, last_error = b"", exc
            if chunk:
                self.offset += len(chunk)
                return chunk
            self.close()
            failures += 1
            if failures > self.retries:
                raise PilotError(
                    f"download stopped at {self.offset} of {self.total} bytes: {last_error}"
                )
            if failures > 1:
                self.sleep(min(2.0**failures, 60.0))
        return b""

    def close(self) -> None:
        if self._response is not None:
            try:
                self._response.close()
            finally:
                self._response = None


# --- Arşivden seçmeli çıkarım ------------------------------------------------

@dataclass
class Extraction:
    files: dict[str, Path]  # sample_id -> yazılan video
    missing: list[str]
    videos_seen: int


def extract_selected(
    fileobj: Any,
    rows: Sequence[Row],
    class_ids: Collection[str],
    dest: str | Path,
    *,
    probe: int = 200,
    log: Callable[[str], None] = print,
) -> Extraction:
    """tar.gz akışından yalnızca rows içindeki videoları dest altına yazar.

    Dosya adı <sample_id><uzantı> olur; arşivdeki yol kullanılmaz. Hepsi
    bulununca okumayı bırakır. class_ids veri setinin bütün sınıflarıdır:
    düzenin okunup okunamadığı bununla denetlenir.
    """
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {r.key: r.sample_id for r in rows}
    files: dict[str, Path] = {}
    seen = readable = 0
    examples: list[str] = []
    with tarfile.open(fileobj=fileobj, mode="r|gz") as tar:
        for member in tar:
            suffix = PurePosixPath(member.name).suffix.lower()
            hidden = PurePosixPath(member.name).name.startswith(".")  # macOS "._" dosyaları
            if not member.isfile() or suffix not in VIDEO_EXTENSIONS or hidden:
                continue
            seen += 1
            if len(examples) < 5:
                examples.append(member.name)
                log(f"archive path: {member.name}")
            key = path_key(member.name, class_ids)
            readable += key is not None
            if seen >= probe and not readable:
                break
            sample_id = wanted.get(key) if key else None
            if sample_id is None or sample_id in files:
                continue
            source = tar.extractfile(member)
            assert source is not None
            target = out / f"{sample_id}{suffix}"
            # Yarım kalan video tamamlanmış sayılmasın: önce .part, sonra yeniden ad.
            part = target.with_name(target.name + ".part")
            with part.open("wb") as fh:
                shutil.copyfileobj(source, fh)
            part.replace(target)
            files[sample_id] = target
            if len(files) % 25 == 0 or len(files) == len(wanted):
                log(f"extracted {len(files)}/{len(wanted)} videos ({seen} seen)")
            if len(files) == len(wanted):
                break
    if seen and not readable:
        raise PilotError(
            "cannot read class, signer and repeat from the archive paths, for example: "
            + ", ".join(examples)
        )
    missing = sorted(set(wanted.values()) - set(files))
    return Extraction(files, missing, seen)


# --- Sabitlenmiş modeller ----------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    url: str
    sha256: str


def read_model_specs(models_js: str | Path) -> dict[str, ModelSpec]:
    """Adres ve özetleri tarayıcının kullandığı web/js/models.js'ten okur."""
    text = Path(models_js).read_text(encoding="utf-8")
    base = re.search(r'const BASE = "([^"]+)"', text)
    plain = text.replace("${BASE}", base.group(1) if base else "")
    specs = {
        name: ModelSpec(url, sha)
        for name, url, sha in re.findall(
            r'(\w+): Object\.freeze\(\{.*?url: `([^`]+)`.*?sha256: "([0-9a-f]{64})"', plain, re.S
        )
    }
    if not base or set(specs) != {"hand", "pose"}:
        raise PilotError(f"cannot read the model pins from {models_js}")
    return specs


def fetch_model(spec: ModelSpec, dest: str | Path, download: Callable[[str], bytes]) -> Path:
    """Modeli indirir; SHA-256 tutmuyorsa dosyayı yazmaz."""
    data = download(spec.url)
    actual = hashlib.sha256(data).hexdigest()
    if actual != spec.sha256:
        raise PilotError(f"SHA-256 mismatch for {spec.url}: got {actual}")
    target = Path(dest) / spec.url.rsplit("/", 1)[-1]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


# --- Deneme koşusu -----------------------------------------------------------

def run_pilot(
    rows: Sequence[Row],
    class_ids: Collection[str],
    open_archive: Callable[[], Any],
    extractor: VideoExtractor,
    video_dir: str | Path,
    out_dir: str | Path,
    *,
    model_variant: str = "unknown",
    model_sha256: dict[str, str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Eksik örneklerin videolarını çıkarır, landmark'ları yazar, rapor üretir.

    out_dir kalıcı klasördür (Drive). Orada .npz'si olan veya videosu diskte
    duran örnek için arşiv tekrar okunmaz. Akış sırasında oturum tamamen
    kapanırsa videolar kaybolur ve akış baştan başlar.
    """
    out = Path(out_dir)
    started = time.perf_counter()
    todo = [r for r in rows if not (out / f"{r.sample_id}.npz").is_file()]
    # Aynı oturumda daha önce yazılmış videolar yeniden indirilmez.
    on_disk = {
        r.sample_id: path
        for r in todo
        for path in Path(video_dir).glob(f"{r.sample_id}.*")
        if path.suffix in VIDEO_EXTENSIONS
    }
    remaining = [r for r in todo if r.sample_id not in on_disk]
    found = Extraction({}, [], 0)
    if remaining:
        found = extract_selected(open_archive(), remaining, class_ids, video_dir, log=log)
    found.files.update(on_disk)
    extracted_at = time.perf_counter()

    by_id = {r.sample_id: r for r in todo}
    samples = [
        Sample(path, by_id[sid].label, by_id[sid].signer_id, sid)
        for sid, path in sorted(found.files.items())
    ]
    batch = run_batch(
        samples, out, extractor,
        model_variant=model_variant, model_sha256=model_sha256, log=log,
    )
    finished = time.perf_counter()

    done = [r for r in rows if (out / f"{r.sample_id}.npz").is_file()]
    write_manifest(out / "manifest.csv", done, {
        r.sample_id: f"{r.sample_id}.mp4" for r in done
    })
    report = {
        "samples": len(done),
        "requested": len(rows),
        "already_done": len(rows) - len(todo),
        "missing": found.missing,
        "selection": summarize(done),
        "batch": batch,
        "video_bytes": sum(p.stat().st_size for p in found.files.values()),
        "npz_bytes": sum((out / f"{r.sample_id}.npz").stat().st_size for r in done),
        "seconds": {
            "archive": round(extracted_at - started, 1),
            "landmarks": round(finished - extracted_at, 1),
            "total": round(finished - started, 1),
        },
    }
    (out / "pilot_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


# --- Drive'dan akış ----------------------------------------------------------

def drive_opener(
    file_id: str, token: Callable[[], str], get: Callable[..., Any]
) -> Callable[[int], Any]:
    """ResumableStream için Drive API (alt=media) açıcısı. get = requests.get."""

    def open_at(offset: int) -> Any:
        response = get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media",
            headers={"Authorization": f"Bearer {token()}", "Range": f"bytes={offset}-"},
            stream=True,
            timeout=120,
        )
        status = response.status_code
        # 401 (süresi dolan token), 429 ve 5xx geçicidir: yeniden denenir.
        if status in (401, 429) or status >= 500:
            response.close()
            raise OSError(f"Drive returned {status}")
        if status not in (200, 206) or (offset and status != 206):
            detail = response.text[:500]
            response.close()
            raise PilotError(f"Drive returned {status} at byte {offset}: {detail}")
        return response.raw

    return open_at
