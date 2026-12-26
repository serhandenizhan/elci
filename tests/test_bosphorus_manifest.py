"""BosphorusSign22k manifest üretici testleri. Veriler uydurmadır."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.extraction import bosphorus_manifest as bm
from src.extraction.batch import read_manifest

SAMPLE_HEADER = "SubsetID,ClassID,ClassName_tr,ClassName_eng,UserID,RepeatID"
CLASS_HEADER = "SubsetID,ClassID,ClassName_tr,ClassName_eng"
SCENARIO_HEADER = "scenario,label_tr,corpus_name,class_ids,variants,samples,signers,min_samples_per_class"


def write(path: Path, header: str, rows: list[str]) -> Path:
    # Gerçek dosyalar UTF-8 BOM ile gelir.
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8-sig")
    return path


@pytest.fixture
def meta(tmp_path):
    classes = write(tmp_path / "classes.csv", CLASS_HEADER, [
        "Health,0001,Kelime,WordA",
        "Health,0002,Kelime_2,WordA",
        "General,0003,Diger,WordB",
        "Finance,0004,Secilmeyen,WordC",
    ])
    sample_rows = []
    for class_id, name in (("0001", "Kelime"), ("0002", "Kelime_2"), ("0003", "Diger"), ("0004", "Secilmeyen")):
        for user in ("User_2", "User_4"):
            sample_rows.append(f"Health,{class_id},{name},X,{user},001")
    samples = write(tmp_path / "samples.csv", SAMPLE_HEADER, sample_rows)
    scenarios = write(tmp_path / "scenarios.csv", SCENARIO_HEADER, [
        "hospital,Ağrı,Kelime,0001 0002,2,4,2,2",
        "hospital,Öteki,Diger,0003,1,2,2,2",
        "pharmacy,Ağrı,Kelime,0001 0002,2,4,2,2",
    ])
    return samples, classes, scenarios


def select(meta, **kwargs):
    samples, classes, scenarios = meta
    return bm.select_rows(samples, classes, scenarios, **kwargs)


def test_variants_are_merged_under_the_turkish_label(meta):
    rows = select(meta)
    assert len(rows) == 6
    assert {r.label for r in rows if r.class_id in ("0001", "0002")} == {"Ağrı"}
    assert {r.label for r in rows if r.class_id == "0003"} == {"Öteki"}
    assert "0004" not in {r.class_id for r in rows}


def test_variants_can_be_kept_apart(meta):
    rows = select(meta, merge_variants=False)
    assert {r.label for r in rows} == {"Ağrı_0001", "Ağrı_0002", "Öteki"}


def test_sample_id_and_signer(meta):
    first = select(meta)[0]
    assert (first.sample_id, first.signer_id) == ("0001_User_2_001", "User_2")


def test_filter_by_scenario_and_label(meta):
    assert {r.class_id for r in select(meta, scenario="pharmacy")} == {"0001", "0002"}
    assert {r.label for r in select(meta, labels=["Öteki"])} == {"Öteki"}


@pytest.mark.parametrize("kwargs, message", [
    ({"labels": ["Yok"]}, "Yok"),
    ({"scenario": "airport"}, "airport"),
])
def test_unknown_filter_is_an_error(meta, kwargs, message):
    with pytest.raises(bm.ManifestError, match=message):
        select(meta, **kwargs)


def test_missing_column_is_an_error(meta, tmp_path):
    _, classes, scenarios = meta
    bad = write(tmp_path / "bad.csv", "SubsetID,ClassID,UserID", ["Health,0001,User_2"])
    with pytest.raises(bm.ManifestError, match="RepeatID"):
        bm.select_rows(bad, classes, scenarios)


def test_class_without_samples_is_an_error(meta, tmp_path):
    samples, classes, _ = meta
    scenarios = write(tmp_path / "s2.csv", SCENARIO_HEADER, ["hospital,Hayalet,Yok,0999,1,0,0,0"])
    with pytest.raises(bm.ManifestError, match="0999"):
        bm.select_rows(samples, classes, scenarios)


def test_one_class_with_two_labels_is_an_error(meta, tmp_path):
    samples, classes, _ = meta
    scenarios = write(tmp_path / "s3.csv", SCENARIO_HEADER, [
        "hospital,Bir,Kelime,0001,1,2,2,2",
        "pharmacy,İki,Kelime,0001,1,2,2,2",
    ])
    with pytest.raises(bm.ManifestError, match="0001"):
        bm.select_rows(samples, classes, scenarios)


def test_duplicate_sample_row_is_an_error(meta, tmp_path):
    _, classes, _ = meta
    scenarios = write(tmp_path / "s4.csv", SCENARIO_HEADER, ["hospital,Ağrı,Kelime,0001,1,2,1,2"])
    row = "Health,0001,Kelime,X,User_2,001"
    dup = write(tmp_path / "dup.csv", SAMPLE_HEADER, [row, row])
    with pytest.raises(bm.ManifestError, match="0001_User_2_001"):
        bm.select_rows(dup, classes, scenarios)


@pytest.mark.parametrize("path, key", [
    ("root/User_2/0001_001.mp4", ("0001", "User_2", "001")),
    ("root/0001/User_2/001.mp4", ("0001", "User_2", "001")),
    ("videos/General/0001/User_2_001.mp4", ("0001", "User_2", "001")),
    ("videos/0001_User_2_001.mp4", ("0001", "User_2", "001")),
])
def test_path_key_reads_common_layouts(path, key):
    assert bm.path_key(path, {"0001", "0002"}) == key


@pytest.mark.parametrize("path", [
    "root/User_2/0001.mp4",       # tekrar numarası yok
    "root/0001/001.mp4",          # işaretçi yok
    "root/0001/User_2/0002_001.mp4",  # iki farklı sınıf
    "root/User_2/0009_001.mp4",   # istenmeyen sınıf
])
def test_path_key_refuses_to_guess(path):
    assert bm.path_key(path, {"0001", "0002"}) is None


def test_match_videos_reports_missing_and_ambiguous(meta):
    rows = select(meta, labels=["Öteki"])
    paths = ["a/User_2/0003_001.mp4", "b/User_2/0003_001.mp4"]
    matched, problems = bm.match_videos(rows, paths)
    assert matched == {}
    assert any("2 files" in p for p in problems) and any("no file" in p for p in problems)


def test_manifest_round_trips_through_the_batch_reader(meta, tmp_path):
    rows = select(meta)
    root = tmp_path / "videos"
    for r in rows:
        f = root / r.signer_id / f"{r.class_id}_{r.repeat_id}.mp4"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    out = tmp_path / "out" / "manifest.csv"
    code = bm.main([
        "--samples-csv", str(meta[0]), "--classes-csv", str(meta[1]), "--scenario-csv", str(meta[2]),
        "--video-dir", str(root), "--out", str(out),
    ])
    assert code == 0
    loaded = read_manifest(out, video_root=root)
    assert len(loaded) == 6
    assert all(s.video_path.is_file() for s in loaded)
    assert loaded[0].label == "Ağrı" and loaded[0].signer_id == "User_2"
    with out.open(encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == ["video_path", "label", "signer_id", "sample_id"]


def test_path_template_needs_no_files(meta, tmp_path):
    out = tmp_path / "manifest.csv"
    code = bm.main([
        "--samples-csv", str(meta[0]), "--classes-csv", str(meta[1]), "--scenario-csv", str(meta[2]),
        "--path-template", "{user_id}/{class_id}_{repeat_id}.mp4", "--out", str(out),
    ])
    assert code == 0
    assert read_manifest(out)[0].video_path == tmp_path / "User_2" / "0001_001.mp4"


def test_report_counts_labels_samples_and_signers(meta):
    report = bm.summarize(select(meta))
    assert report["labels"] == 2 and report["classes"] == 3
    assert report["samples"] == 6 and report["signers"] == 2
    assert report["per_label"]["Ağrı"] == {"samples": 4, "signers": 2}


def test_output_inside_the_repository_is_refused(meta):
    inside = Path(bm.__file__).resolve().parents[2] / "manifest.csv"
    code = bm.main([
        "--samples-csv", str(meta[0]), "--classes-csv", str(meta[1]), "--scenario-csv", str(meta[2]),
        "--path-template", "{class_id}.mp4", "--out", str(inside),
    ])
    assert code == 2 and not inside.exists()
