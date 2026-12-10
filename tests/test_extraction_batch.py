"""Toplu çıkarım hattı testleri. Gerçek model veya video gerekmez."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.extraction import batch
from src.extraction.batch import (
    Sample,
    check_output_dir,
    load_normalized,
    load_sample,
    read_manifest,
    run_batch,
    scan_video_dir,
)
from src.extraction.mediapipe_extractor import (
    ExtractorConfig,
    MediaPipeExtractor,
    model_variant_string,
)
from src.preprocessing.normalize import normalize_sequence
from src.preprocessing.schema import CONTRACT_VERSION, LEFT_SHOULDER, RIGHT_SHOULDER


def _hand(x):
    return [[x, 0.3, 0.0] for _ in range(21)]


def _pose():
    pose = [[0.5, 0.5, 0.0] for _ in range(13)]
    pose[LEFT_SHOULDER] = [0.6, 0.5, 0.0]
    pose[RIGHT_SHOULDER] = [0.4, 0.5, 0.0]
    return pose


def _payloads(frames=5, aspect=0.5625, with_hands=True):
    out = []
    for i in range(frames):
        out.append({
            "ts": i * 40,
            "pose": _pose(),
            "left_hand": _hand(0.7) if with_hands and i % 2 == 0 else None,
            "right_hand": None,
            "aspect_ratio": aspect,
        })
    return out


class FakeExtractor:
    """extract_video'yu taklit eder; adında 'bad' geçen videolar hata verir."""

    def __init__(self, frames=5, with_hands=True):
        self.calls: list[Path] = []
        self.frames = frames
        self.with_hands = with_hands

    def extract_video(self, video_path):
        self.calls.append(Path(video_path))
        if "bad" in Path(video_path).name:
            raise OSError(f"cannot open video: {video_path}")
        if "empty" in Path(video_path).name:
            return []
        return _payloads(self.frames, with_hands=self.with_hands)


@pytest.fixture
def videos(tmp_path):
    root = tmp_path / "videos"
    root.mkdir()
    for name in ("a.mp4", "b.mp4", "bad.mp4"):
        (root / name).write_bytes(b"x")
    return root


def _samples(videos: Path, names=("a", "b")):
    return [
        Sample(videos / f"{n}.mp4", label=f"L_{n}", signer_id=f"S_{n}", sample_id=n) for n in names
    ]


def _quiet(*_):
    pass


# --- .npz içeriği -------------------------------------------------------------

def test_npz_schema_and_dtypes(videos, tmp_path):
    out = tmp_path / "out"
    summary = run_batch(_samples(videos), out, FakeExtractor(), model_variant="mp=1;x", log=_quiet)
    assert summary["succeeded"] == 2
    with np.load(out / "a.npz", allow_pickle=False) as data:
        assert set(data.files) == {
            "landmarks", "mask", "timestamps_ms", "aspect_ratio",
            "label", "signer_id", "sample_id", "contract_version", "model_variant",
        }
        assert data["landmarks"].shape == (5, 55, 3) and data["landmarks"].dtype == np.float32
        assert data["mask"].shape == (5, 55) and data["mask"].dtype == np.bool_
        assert data["timestamps_ms"].shape == (5,) and data["timestamps_ms"].dtype == np.int64
        assert data["aspect_ratio"].shape == () and data["aspect_ratio"].dtype == np.float64
    sample = load_sample(out / "a.npz")
    assert sample["label"] == "L_a" and sample["signer_id"] == "S_a" and sample["sample_id"] == "a"
    assert sample["contract_version"] == CONTRACT_VERSION
    assert sample["model_variant"] == "mp=1;x"
    assert sample["aspect_ratio"] == 0.5625
    assert sample["timestamps_ms"].tolist() == [0, 40, 80, 120, 160]
    assert not sample["mask"][1, 13:34].any() and sample["mask"][0, 13:34].all()


def test_load_normalized_matches_reference(videos, tmp_path):
    out = tmp_path / "out"
    run_batch(_samples(videos, ("a",)), out, FakeExtractor(), log=_quiet)
    data = load_sample(out / "a.npz")
    ref, ref_mask = normalize_sequence(data["landmarks"].astype(np.float64), data["mask"], data["aspect_ratio"])
    norm, mask = load_normalized(out / "a.npz")
    assert norm.dtype == np.float32
    np.testing.assert_allclose(norm, ref, atol=1e-6)
    np.testing.assert_array_equal(mask, ref_mask)


def test_no_temp_files_left(videos, tmp_path):
    out = tmp_path / "out"
    run_batch(_samples(videos), out, FakeExtractor(), log=_quiet)
    assert sorted(p.name for p in out.iterdir()) == ["a.npz", "b.npz", "failed.jsonl", "summary.json"]


# --- Resume / overwrite ---------------------------------------------------------

def test_resume_skips_existing(videos, tmp_path):
    out = tmp_path / "out"
    run_batch(_samples(videos), out, FakeExtractor(), log=_quiet)
    second = FakeExtractor()
    summary = run_batch(_samples(videos), out, second, log=_quiet)
    assert second.calls == []
    assert (summary["succeeded"], summary["skipped"], summary["failed"]) == (0, 2, 0)
    # Atlanan örnekler de ortalamalara dahildir.
    assert summary["mean_frames"] == 5


def test_overwrite_reextracts(videos, tmp_path):
    out = tmp_path / "out"
    run_batch(_samples(videos), out, FakeExtractor(frames=3), log=_quiet)
    second = FakeExtractor(frames=6)
    summary = run_batch(_samples(videos), out, second, overwrite=True, log=_quiet)
    assert len(second.calls) == 2 and summary["succeeded"] == 2 and summary["skipped"] == 0
    assert load_sample(out / "a.npz")["landmarks"].shape[0] == 6


def test_corrupt_existing_npz_is_redone(videos, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.npz").write_bytes(b"not a zip")
    extractor = FakeExtractor()
    summary = run_batch(_samples(videos, ("a",)), out, extractor, log=_quiet)
    assert len(extractor.calls) == 1 and summary["succeeded"] == 1
    assert load_sample(out / "a.npz")["landmarks"].shape[0] == 5


# --- Hata toleransı ---------------------------------------------------------------

def test_bad_video_logged_and_batch_continues(videos, tmp_path):
    out = tmp_path / "out"
    samples = [
        Sample(videos / "bad.mp4", "L", "S", "bad"),
        Sample(videos / "missing.mp4", "L", "S", "missing"),
        Sample(videos / "a.mp4", "L", "S", "a"),
    ]
    summary = run_batch(samples, out, FakeExtractor(), log=_quiet)
    assert (summary["total"], summary["succeeded"], summary["failed"]) == (3, 1, 2)
    assert (out / "a.npz").exists() and not (out / "bad.npz").exists()
    records = [json.loads(line) for line in (out / "failed.jsonl").read_text().splitlines()]
    assert [r["sample_id"] for r in records] == ["bad", "missing"]
    assert records[0]["error_type"] == "OSError" and "cannot open" in records[0]["error"]
    assert records[1]["error_type"] == "FileNotFoundError"


def test_zero_frame_video_fails(videos, tmp_path):
    (videos / "empty.mp4").write_bytes(b"x")
    out = tmp_path / "out"
    summary = run_batch([Sample(videos / "empty.mp4", "L", "S", "empty")], out, FakeExtractor(), log=_quiet)
    assert summary["failed"] == 1 and not (out / "empty.npz").exists()


def test_failed_jsonl_resets_each_run(videos, tmp_path):
    out = tmp_path / "out"
    run_batch([Sample(videos / "bad.mp4", "L", "S", "bad")], out, FakeExtractor(), log=_quiet)
    assert (out / "failed.jsonl").read_text().strip() != ""
    run_batch(_samples(videos, ("a",)), out, FakeExtractor(), log=_quiet)
    assert (out / "failed.jsonl").read_text() == ""


# --- summary.json -------------------------------------------------------------------

def test_summary_json_values(videos, tmp_path):
    out = tmp_path / "out"
    samples = _samples(videos) + [Sample(videos / "bad.mp4", "L", "S", "bad")]
    run_batch(samples, out, FakeExtractor(frames=5), model_variant="v", model_sha256={"hand": "h"}, log=_quiet)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["total"] == 3 and summary["succeeded"] == 2 and summary["skipped"] == 0 and summary["failed"] == 1
    assert summary["mean_frames"] == 5
    # 5 karenin 3'ünde (çift indeksler) sol el var.
    assert summary["hand_detection_rate"] == pytest.approx(3 / 5)
    assert summary["contract_version"] == CONTRACT_VERSION
    assert summary["model_variant"] == "v" and summary["model_sha256"] == {"hand": "h"}


def test_summary_without_hands_and_empty_batch(videos, tmp_path):
    out = tmp_path / "out"
    run_batch(_samples(videos), out, FakeExtractor(with_hands=False), log=_quiet)
    assert json.loads((out / "summary.json").read_text())["hand_detection_rate"] == 0.0
    out2 = tmp_path / "out2"
    summary = run_batch([], out2, FakeExtractor(), log=_quiet)
    assert summary["total"] == 0 and summary["mean_frames"] == 0.0


# --- iCloud koruması ---------------------------------------------------------------

ICLOUD = "Mobile Documents/com~apple~CloudDocs"


def test_icloud_output_rejected(tmp_path):
    with pytest.raises(ValueError, match="iCloud"):
        check_output_dir(Path("/Users/x") / "Library" / ICLOUD / "elci" / "data")


def test_icloud_nosync_and_flag_allowed():
    base = Path("/Users/x/Library") / ICLOUD / "elci"
    assert check_output_dir(base / "data.nosync" / "lm") == base / "data.nosync" / "lm"
    assert check_output_dir(base / "data", allow_icloud=True) == base / "data"


def test_non_icloud_output_allowed(tmp_path):
    assert check_output_dir(tmp_path / "out") == (tmp_path / "out").resolve()


def test_run_batch_rejects_icloud_before_writing(videos, tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "_ICLOUD_MARKER", str(tmp_path.resolve().as_posix()))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="iCloud"):
        run_batch(_samples(videos), out, FakeExtractor(), log=_quiet)
    assert not out.exists()
    run_batch(_samples(videos), out, FakeExtractor(), allow_icloud=True, log=_quiet)
    assert (out / "a.npz").exists()


def test_symlink_into_icloud_is_resolved(tmp_path, monkeypatch):
    real = tmp_path / "fake_icloud"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setattr(batch, "_ICLOUD_MARKER", real.resolve().as_posix())
    with pytest.raises(ValueError, match="iCloud"):
        check_output_dir(link / "out")


# --- Manifest ve klasör ---------------------------------------------------------------

def test_read_csv_manifest_relative_paths(tmp_path):
    manifest = tmp_path / "m.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_path", "label", "signer_id", "sample_id"])
        w.writerow(["v/one.mp4", "hello", "s1", "one"])
        w.writerow(["v/two.mp4", "bye", "s2", ""])  # sample_id dosya adından
    samples = read_manifest(manifest)
    assert samples[0] == Sample(tmp_path / "v/one.mp4", "hello", "s1", "one")
    assert samples[1].sample_id == "two"
    other = read_manifest(manifest, video_root=tmp_path / "elsewhere")
    assert other[0].video_path == tmp_path / "elsewhere/v/one.mp4"


def test_read_json_manifest(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"video_path": "/abs/x.mp4", "label": "a", "signer_id": "s", "sample_id": "x"}]))
    assert read_manifest(manifest)[0].video_path == Path("/abs/x.mp4")


@pytest.mark.parametrize("sample_id", ["../evil", "a/b", ".hidden", "a b"])
def test_invalid_sample_id_rejected(tmp_path, sample_id):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"video_path": "x.mp4", "sample_id": sample_id}]))
    with pytest.raises(ValueError, match="sample_id"):
        read_manifest(manifest)


def test_duplicate_sample_id_rejected(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"video_path": "a/x.mp4"}, {"video_path": "b/x.mp4"}]))
    with pytest.raises(ValueError, match="duplicate"):
        read_manifest(manifest)


def test_csv_without_video_path_column_rejected(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("path,label\nx.mp4,a\n")
    with pytest.raises(ValueError, match="video_path"):
        read_manifest(manifest)


def test_scan_video_dir(tmp_path):
    (tmp_path / "hello").mkdir()
    (tmp_path / "hello" / "s1_a.mp4").write_bytes(b"x")
    (tmp_path / "top.avi").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / ".hidden.mp4").write_bytes(b"x")
    samples = scan_video_dir(tmp_path)
    assert {(s.sample_id, s.label) for s in samples} == {("s1_a", "hello"), ("top", "")}


# --- Model varyantı meta verisi ----------------------------------------------------

def test_model_variant_matches_browser_models(tmp_path):
    config = ExtractorConfig(hand_model_path=tmp_path / "h.task", pose_model_path=tmp_path / "p.task")
    text = model_variant_string(config)
    assert "hand_landmarker=float16" in text and "pose_landmarker=lite-float16" in text
    assert "mediapipe=" in text


def test_model_fingerprint(tmp_path):
    hand, pose = tmp_path / "h.task", tmp_path / "p.task"
    hand.write_bytes(b"hand")
    pose.write_bytes(b"pose")
    extractor = MediaPipeExtractor(ExtractorConfig(hand_model_path=hand, pose_model_path=pose))
    fp = extractor.model_fingerprint()
    import hashlib

    assert fp == {"hand": hashlib.sha256(b"hand").hexdigest(), "pose": hashlib.sha256(b"pose").hexdigest()}


# --- Komut satırı ------------------------------------------------------------------

def test_cli_rejects_icloud_output_before_loading_models(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(batch, "_ICLOUD_MARKER", tmp_path.resolve().as_posix())
    code = batch.main([
        "--video-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
        "--hand-model", str(tmp_path / "h.task"), "--pose-model", str(tmp_path / "p.task"),
    ])
    assert code == 2 and "iCloud" in capsys.readouterr().err


# --- İnceleme bulguları -----------------------------------------------------------

@pytest.mark.parametrize("sample_id", ["../evil", "a/b", ".hidden", "", "a b"])
def test_direct_sample_construction_validates_sample_id(sample_id):
    with pytest.raises(ValueError, match="sample_id"):
        Sample(Path("x.mp4"), "L", "S", sample_id)


def test_nosync_must_be_a_directory_suffix():
    base = Path("/Users/x/Library") / ICLOUD / "elci"
    # Alt dize olarak geçen ".nosync" korumayı atlatmamalı.
    with pytest.raises(ValueError, match="iCloud"):
        check_output_dir(base / "data" / "a.nosync.txt")
    with pytest.raises(ValueError, match="iCloud"):
        check_output_dir(base / "my.nosyncish" / "lm")
    assert check_output_dir(base / "lm.nosync" / "deep") == base / "lm.nosync" / "deep"


def test_temp_file_name_contains_pid(videos, tmp_path, monkeypatch):
    seen = []
    real_replace = batch.os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        real_replace(src, dst)

    monkeypatch.setattr(batch.os, "replace", spy)
    run_batch(_samples(videos, ("a",)), tmp_path / "out", FakeExtractor(), log=_quiet)
    assert seen == [f".tmp-{batch.os.getpid()}-a.npz"]


def test_existing_npz_with_wrong_landmark_shape_is_redone(videos, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    np.savez_compressed(
        out / "a.npz",
        landmarks=np.zeros((5, 54, 3), np.float32),
        mask=np.zeros((5, 55), bool),
        timestamps_ms=np.zeros(5, np.int64),
        aspect_ratio=np.asarray(1.0),
    )
    extractor = FakeExtractor()
    summary = run_batch(_samples(videos, ("a",)), out, extractor, log=_quiet)
    assert len(extractor.calls) == 1 and summary["succeeded"] == 1
    assert load_sample(out / "a.npz")["landmarks"].shape == (5, 55, 3)


def test_existing_npz_without_aspect_ratio_is_redone(videos, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    np.savez_compressed(
        out / "a.npz",
        landmarks=np.zeros((5, 55, 3), np.float32),
        mask=np.zeros((5, 55), bool),
        timestamps_ms=np.zeros(5, np.int64),
    )
    extractor = FakeExtractor()
    summary = run_batch(_samples(videos, ("a",)), out, extractor, log=_quiet)
    assert len(extractor.calls) == 1 and summary["succeeded"] == 1


def test_aspect_ratio_taken_from_first_frame(videos, tmp_path):
    class Ext(FakeExtractor):
        def extract_video(self, video_path):
            payloads = _payloads(3, aspect=0.5)
            payloads[1]["aspect_ratio"] = 0.9
            return payloads

    run_batch(_samples(videos, ("a",)), tmp_path / "out", Ext(), log=_quiet)
    assert load_sample(tmp_path / "out" / "a.npz")["aspect_ratio"] == 0.5
