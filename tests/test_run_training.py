"""run_training ve trimming testleri.

Bütün veri sentetiktir: testler hattın çalıştığını gösterir, model başarısı
hakkında bir şey söylemez.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.api.segmenter import LIVE_CONFIG
from src.preprocessing.schema import CONTRACT_VERSION

torch = pytest.importorskip("torch")

from src.models.calibration import TemperatureScaler  # noqa: E402
from src.models.dataset import load_npz_clip  # noqa: E402
from src.models.predictor import TorchSignPredictor  # noqa: E402
from src.models.run_training import (  # noqa: E402
    load_clips,
    main,
    make_split,
    run,
    top_k_accuracy,
)
from src.models.trimming import trim_clip  # noqa: E402
from src.extraction.batch import read_manifest  # noqa: E402

LABELS = ("Ambulans", "Doktor", "İlaç")
SIGNERS = ("User_2", "User_4", "User_5", "User_6", "User_7")
SMALL = {"d_model": 16, "lstm_hidden": 8, "lstm_layers": 1, "n_layers": 1, "ff_dim": 32, "max_frames": 64}
FAST = {"epochs": 2, "batch_size": 8, "device": "cpu"}


def raw_frames(t: int, rng: np.random.Generator, label: int = 0):
    """batch.py biçiminde ham klip: omuzlar sabit, eller sınıfa göre hareketli."""
    lm = np.tile(np.array([0.5, 0.6, 0.0], dtype=np.float32), (t, 55, 1))
    lm[:, 5] = (0.6, 0.5, 0.0)
    lm[:, 6] = (0.4, 0.5, 0.0)
    phase = np.linspace(0, 2 * np.pi * (label + 1), t)
    lm[:, 13:, 0] += (0.1 * np.sin(phase))[:, None].astype(np.float32)
    lm += rng.normal(0, 0.002, lm.shape).astype(np.float32)
    return lm, np.ones((t, 55), dtype=bool)


def write_npz(path, lm, mk, sample_id, signer_id, version=CONTRACT_VERSION):
    np.savez_compressed(
        path,
        landmarks=lm,
        mask=mk,
        timestamps_ms=np.arange(lm.shape[0], dtype=np.int64) * 33,
        aspect_ratio=np.float64(0.5625),
        sample_id=np.asarray(sample_id),
        signer_id=np.asarray(signer_id),
        contract_version=np.asarray(version),
    )


def make_dataset(root, per_pair: int = 2):
    rng = np.random.default_rng(0)
    data = root / "npz"
    data.mkdir()
    rows = []
    for li, label in enumerate(LABELS):
        for signer in SIGNERS:
            for rep in range(per_pair):
                sample_id = f"c{li}_{signer}_{rep}"
                lm, mk = raw_frames(int(rng.integers(20, 40)), rng, li)
                write_npz(data / f"{sample_id}.npz", lm, mk, sample_id, signer)
                rows.append(
                    {"video_path": f"{sample_id}.mp4", "label": label, "signer_id": signer, "sample_id": sample_id}
                )
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest, data


def test_both_models_share_split_and_write_outputs(tmp_path) -> None:
    manifest, data = make_dataset(tmp_path)
    out = tmp_path / "run"
    rows = run(manifest, data, out, model_options=SMALL, train_options=FAST, log=lambda *_: None)

    assert [r["arch"] for r in rows] == ["bilstm", "transformer"]
    assert rows[0]["fingerprint"] == rows[1]["fingerprint"]
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))["signers"]
    assert sorted(split["train"] + split["val"] + split["test"]) == sorted(SIGNERS)
    assert not set(split["train"]) & set(split["test"]) and not set(split["val"]) & set(split["test"])
    for arch in ("bilstm", "transformer"):
        for name in ("best.pt", "summary.json", "run_config.json", "test_metrics.json", "predictions.npz"):
            assert (out / arch / name).is_file(), (arch, name)
        metrics = json.loads((out / arch / "test_metrics.json").read_text(encoding="utf-8"))
        assert metrics["num_test"] == len(LABELS) * 2 * len(split["test"])
        assert 0.0 <= metrics["top1"] <= metrics["top5"] <= 1.0
        assert 0.0 <= metrics["ece_after"] <= 1.0
        # Sunucu tarafının kullanacağı yükleyici aynı checkpoint'i açabilmeli.
        predictor = TorchSignPredictor.from_checkpoint(out / arch / "best.pt")
        assert predictor.labels == LABELS
    assert "| bilstm |" in (out / "comparison.md").read_text(encoding="utf-8")


def test_report_measures_distorted_clips_and_live_augment_flag(tmp_path) -> None:
    manifest, data = make_dataset(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": SMALL, "train": FAST}), encoding="utf-8")
    out = tmp_path / "run"
    args = ["--manifest", str(manifest), "--data-dir", str(data), "--out-dir", str(out)]
    args += ["--arch", "bilstm", "--config", str(config)]
    assert main([*args, "--live-augment"]) == 0

    recorded = json.loads((out / "bilstm" / "run_config.json").read_text(encoding="utf-8"))
    assert recorded["augment"]["crop_prob"] == 0.5
    metrics = json.loads((out / "bilstm" / "test_metrics.json").read_text(encoding="utf-8"))
    assert {"idle_hand_removed", "cropped_masked", "cropped_noisy", "frames_22", "live_like"} == set(
        metrics["distorted"]
    )
    assert all(0.0 <= m["top1"] <= 1.0 for m in metrics["distorted"].values())
    assert "| bilstm | live_like |" in (out / "comparison.md").read_text(encoding="utf-8")
    assert main([*args, "--live-augment", "--no-augment"]) == 2


def test_mirror_augment_flag_sets_mirror_prob_and_rejects_no_augment(tmp_path) -> None:
    """--mirror-augment mirror_prob'u açar ve --no-augment ile birlikte reddedilir."""
    manifest, data = make_dataset(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": SMALL, "train": FAST}), encoding="utf-8")
    out = tmp_path / "run"
    args = ["--manifest", str(manifest), "--data-dir", str(data), "--out-dir", str(out)]
    args += ["--arch", "bilstm", "--config", str(config)]
    assert main([*args, "--mirror-augment"]) == 0

    recorded = json.loads((out / "bilstm" / "run_config.json").read_text(encoding="utf-8"))
    assert recorded["augment"]["mirror_prob"] == 0.5
    assert main([*args, "--mirror-augment", "--no-augment"]) == 2


def test_separate_runs_are_compared_only_with_same_data(tmp_path) -> None:
    manifest, data = make_dataset(tmp_path)
    out = tmp_path / "run"
    kwargs = dict(model_options=SMALL, train_options=FAST, log=lambda *_: None)
    run(manifest, data, out, archs=("bilstm",), **kwargs)
    rows = run(manifest, data, out, archs=("transformer",), **kwargs)
    assert len(rows) == 2
    # Aynı bölme ama farklı kırpma: eski koşu tabloya girmez.
    rows = run(manifest, data, out, archs=("transformer",), trim="live", **kwargs)
    assert [r["arch"] for r in rows] == ["transformer"]
    # Eğitim ya da artırma ayarı farklıysa da aynı tabloya girmez.
    for changed in ({"train_options": {**FAST, "epochs": 1}}, {"augment": False}):
        run(manifest, data, out, archs=("bilstm",), **kwargs)
        rows = run(manifest, data, out, archs=("transformer",), **{**kwargs, **changed})
        assert [r["arch"] for r in rows] == ["transformer"]
    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| Val Top-1 |" in table and "| Val Word Top-1 | Word Top-1 | Word Top-5 |" in table
    # Farklı bölme aynı klasöre yazılamaz.
    with pytest.raises(ValueError, match="different split"):
        run(manifest, data, out, val_signers=["User_2"], test_signers=["User_4"], **kwargs)


def test_make_split_is_stable_and_validates_explicit_signers() -> None:
    assert make_split(SIGNERS, seed=42) == make_split(list(reversed(SIGNERS)), seed=42)
    split = make_split(SIGNERS, seed=42, val_signers=["User_2"], test_signers=["User_4"])
    assert split["train"] == ["User_5", "User_6", "User_7"]
    with pytest.raises(ValueError):
        make_split(SIGNERS, seed=42, test_signers=["User_4"])
    with pytest.raises(ValueError):
        make_split(SIGNERS, seed=42, val_signers=["User_4"], test_signers=["User_4"])
    with pytest.raises(ValueError):
        make_split(SIGNERS, seed=42, val_signers=["User_2"], test_signers=["User_9"])


def test_automatic_split_keeps_small_signers_in_train() -> None:
    signers = [s for s in SIGNERS for _ in range(100)] + ["User_3"] * 3
    for seed in range(30):
        split = make_split(signers, seed=seed)
        assert "User_3" in split["train"]
    # Elle seçim yine mümkün.
    assert make_split(signers, seed=0, val_signers=["User_3"], test_signers=["User_2"])["val"] == ["User_3"]


def test_missing_and_mismatched_files_are_rejected(tmp_path) -> None:
    manifest, data = make_dataset(tmp_path)
    samples = read_manifest(manifest)
    first = data / f"{samples[0].sample_id}.npz"

    lm, mk = raw_frames(20, np.random.default_rng(1))
    write_npz(first, lm, mk, samples[0].sample_id, "User_9")
    with pytest.raises(ValueError, match="signer_id"):
        load_clips(samples, data)

    write_npz(first, lm, mk, samples[0].sample_id, samples[0].signer_id, version="0")
    with pytest.raises(ValueError, match="contract_version"):
        load_clips(samples, data)

    first.unlink()
    with pytest.raises(FileNotFoundError):
        load_clips(samples, data)
    loaded = load_clips(samples, data, allow_missing=True)
    assert loaded.report["missing_samples"] == [samples[0].sample_id]
    assert loaded.report["used_samples"] == len(samples) - 1


def test_version_is_optional_only_outside_training(tmp_path) -> None:
    lm, mk = raw_frames(5, np.random.default_rng(0))
    path = tmp_path / "old.npz"
    np.savez_compressed(path, landmarks=lm, mask=mk, aspect_ratio=np.float64(1.0))
    load_npz_clip(path)
    with pytest.raises(ValueError, match="contract_version"):
        load_npz_clip(path, require_version=True)


def moving_clip(pattern: list[tuple[int, bool]]):
    """(kare sayısı, hareketli mi) parçalarından normalize klip üretir."""
    lm, x, step = [], 0.0, 0.1  # 0.1 omuz genişliği / 33 ms, yaklaşık 3 birim/s
    for count, moving in pattern:
        for _ in range(count):
            if moving:
                x += step
                if abs(x) >= 0.5:
                    step = -step
            frame = np.zeros((55, 3), dtype=np.float32)
            frame[13:, 0] = x
            lm.append(frame)
    lm = np.stack(lm)
    return lm, np.ones(lm.shape[:2], dtype=bool), np.arange(len(lm), dtype=np.int64) * 33


def test_trim_removes_rest_frames_and_handles_split_signs() -> None:
    lm, mk, ts = moving_clip([(20, False), (30, True), (20, False)])
    out, out_mask, n = trim_clip(lm, mk, ts, LIVE_CONFIG)
    # Üst sınır segmenter ayarına (ör. pre-roll) bağlı kalmasın diye gevşek.
    assert n == 1 and 20 <= out.shape[0] < lm.shape[0] and out_mask.shape == out.shape[:2]

    lm, mk, ts = moving_clip([(15, True), (30, False), (40, True)])
    longest, _, n = trim_clip(lm, mk, ts, LIVE_CONFIG, multi="longest")
    span, _, _ = trim_clip(lm, mk, ts, LIVE_CONFIG, multi="span")
    assert n == 2 and longest.shape[0] < span.shape[0] <= lm.shape[0]

    # Hiç hareket yoksa klip atılmaz, olduğu gibi kalır.
    lm, mk, ts = moving_clip([(30, False)])
    out, _, n = trim_clip(lm, mk, ts, LIVE_CONFIG)
    assert n == 0 and out.shape[0] == 30

    with pytest.raises(ValueError):
        trim_clip(lm, mk, ts[:-1], LIVE_CONFIG)


def test_top_k_accuracy() -> None:
    probs = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]])
    labels = np.array([1, 2])
    assert top_k_accuracy(probs, labels, 1) == 0.5
    assert top_k_accuracy(probs, labels, 5) == 1.0


def test_cli_runs_and_reports_errors(tmp_path, capsys) -> None:
    manifest, data = make_dataset(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": SMALL}), encoding="utf-8")
    args = ["--manifest", str(manifest), "--data-dir", str(data), "--config", str(config),
            "--arch", "bilstm", "--epochs", "1", "--device", "cpu"]
    assert main([*args, "--out-dir", str(tmp_path / "ok"), "--trim", "live"]) == 0
    assert main([*args, "--out-dir", str(tmp_path / "bad"), "--val-signers", "User_2"]) == 2
    assert "val-signers" in capsys.readouterr().err


def test_temperature_is_not_fitted_without_validation_errors() -> None:
    logits = np.eye(3, dtype=np.float32)[np.arange(30) % 3] * 4.0
    labels = np.arange(30) % 3
    assert TemperatureScaler().fit(logits, labels) == 1.0
    # Tek bir hata bile T'yi belirlenebilir yapar.
    labels[0] = 1
    assert TemperatureScaler().fit(logits, labels) != 1.0


def test_notebook_run_folder_depends_on_the_data(tmp_path) -> None:
    notebook = Path(__file__).parents[1] / "notebooks" / "bosphorus_pilot_training.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if "run_root =" in "".join(c["source"]))

    def run_root(per_pair: int) -> Path:
        root = tmp_path / str(per_pair)
        data = root / "pilot_hospital"
        data.mkdir(parents=True)
        manifest, _ = make_dataset(root, per_pair=per_pair)
        manifest.rename(data / "manifest.csv")
        namespace = {"DRIVE_ROOT": str(root), "SCENARIO": "hospital", "SEED": 42}
        exec(source, namespace)
        return namespace["run_root"]

    assert run_root(1).name != run_root(2).name
