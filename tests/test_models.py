"""src/models testleri: veri seti, mimariler, kalibrasyon, eğitim ve predictor.

torch kurulu değilse bütün dosya atlanır (CI CPU torch kurar).
Yerelde: pip install -r requirements-ml.txt
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.api.inference import GENERAL_SCENARIO, Recognizer, Scenario, SignPredictor  # noqa: E402
from src.models.architectures import (  # noqa: E402
    ModelConfig,
    SignBiLSTM,
    SignTransformer,
    build_model,
)
from src.models.calibration import (  # noqa: E402
    TemperatureScaler,
    expected_calibration_error,
    select_threshold,
    softmax_np,
    sweep_thresholds,
)
from src.models.dataset import (  # noqa: E402
    AugmentConfig,
    LandmarkClipDataset,
    NpzClipDataset,
    augment_clip,
    collate_fn,
    load_npz_clip,
    resample_clip,
)
from src.models.predictor import TorchSignPredictor  # noqa: E402
from src.preprocessing.normalize import normalize_sequence  # noqa: E402
from src.models.trainer import (  # noqa: E402
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
    select_device,
    set_seed,
    train,
)

ARCHS = ("bilstm", "transformer")
LABELS = ("merhaba", "doktor", "ilaç", "ağrı")
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def small_config(arch: str, num_classes: int = len(LABELS), **kw) -> ModelConfig:
    base = dict(
        arch=arch, num_classes=num_classes, d_model=32, lstm_hidden=24, lstm_layers=1,
        n_heads=4, n_layers=2, ff_dim=64, max_frames=64, dropout=0.0,
    )
    base.update(kw)
    return ModelConfig(**base)


def make_clip(rng: np.random.Generator, t: int, label: int = 0):
    """Sınıfa göre farklı hareket deseni olan sentetik normalize klip."""
    base = rng.normal(0.0, 0.05, size=(55, 3)).astype(np.float32)
    phase = np.linspace(0.0, 2 * np.pi, t, dtype=np.float32)
    motion = np.zeros((t, 55, 3), dtype=np.float32)
    # Her sınıf ellerin x/y eksenlerinde farklı frekans ve yönde hareket eder.
    motion[:, 13:, label % 2] = np.sin((label + 1) * phase)[:, None] * 0.5
    motion[:, 13:, 2] = label * 0.2
    lm = base[None] + motion + rng.normal(0.0, 0.02, size=(t, 55, 3)).astype(np.float32)
    mask = np.ones((t, 55), dtype=bool)
    # Rastgele bir el bazen kayıp.
    if rng.random() < 0.3:
        mask[:, 34:] = False
    lm[~mask] = 0.0
    return lm.astype(np.float32), mask


def synthetic_dataset(n: int, seed: int, augment: AugmentConfig | None = None):
    rng = np.random.default_rng(seed)
    clips, labels = [], []
    for i in range(n):
        label = i % len(LABELS)
        clips.append(make_clip(rng, int(rng.integers(12, 40)), label))
        labels.append(label)
    return LandmarkClipDataset(clips, labels, augment=augment, seed=seed, max_frames=64)


def batch_from(clips_lengths, seed: int = 0):
    rng = np.random.default_rng(seed)
    items = []
    for i, t in enumerate(clips_lengths):
        lm, mk = make_clip(rng, t, i % len(LABELS))
        items.append({
            "landmarks": torch.from_numpy(lm),
            "mask": torch.from_numpy(mk),
            "label": torch.tensor(i % len(LABELS)),
        })
    return collate_fn(items)


# --- Veri seti ------------------------------------------------------------


def test_collate_pads_and_builds_key_padding_mask() -> None:
    batch = batch_from([5, 9, 3])
    assert batch["landmarks"].shape == (3, 9, 55, 3)
    assert batch["mask"].shape == (3, 9, 55)
    assert batch["landmarks"].dtype == torch.float32
    assert batch["lengths"].tolist() == [5, 9, 3]
    # True = dolgu
    assert batch["pad_mask"][0].tolist() == [False] * 5 + [True] * 4
    assert not batch["pad_mask"][1].any()
    assert torch.all(batch["landmarks"][2, 3:] == 0)
    assert not batch["mask"][2, 3:].any()


def test_augmentation_is_seeded_and_keeps_masked_points_zero() -> None:
    rng = np.random.default_rng(1)
    lm, mk = make_clip(rng, 30, 2)
    cfg = AugmentConfig(joint_drop_prob=0.2, frame_drop_prob=0.2)
    a1 = augment_clip(lm, mk, cfg, np.random.default_rng(7))
    a2 = augment_clip(lm, mk, cfg, np.random.default_rng(7))
    a3 = augment_clip(lm, mk, cfg, np.random.default_rng(8))
    np.testing.assert_array_equal(a1[0], a2[0])
    np.testing.assert_array_equal(a1[1], a2[1])
    assert not (a1[0].shape == a3[0].shape and np.array_equal(a1[0], a3[0]))
    for out_lm, out_mk in (a1, a3):
        assert out_lm.dtype == np.float32
        assert out_lm.shape[1:] == (55, 3) and out_mk.shape == out_lm.shape[:2]
        assert out_lm.shape[0] >= cfg.min_frames
        assert np.all(out_lm[~out_mk] == 0.0)
        assert np.all(np.isfinite(out_lm))
    # Girdi değişmemeli.
    assert np.all(lm[~mk] == 0.0)


def test_dataset_augmentation_depends_on_epoch_and_index_only() -> None:
    ds = synthetic_dataset(4, seed=3, augment=AugmentConfig())
    ds.set_epoch(1)
    first = ds[2]["landmarks"].clone()
    _ = ds[0]
    assert torch.equal(ds[2]["landmarks"], first)
    ds.set_epoch(2)
    assert not (ds[2]["landmarks"].shape == first.shape and torch.equal(ds[2]["landmarks"], first))


def test_resample_clip_keeps_mask_consistent() -> None:
    lm, mk = make_clip(np.random.default_rng(0), 100, 1)
    out_lm, out_mk = resample_clip(lm, mk, 32)
    assert out_lm.shape == (32, 55, 3) and out_mk.shape == (32, 55)
    assert np.all(out_lm[~out_mk] == 0.0)


def test_npz_dataset_reads_extractor_keys(tmp_path) -> None:
    rng = np.random.default_rng(0)
    lm, mk = make_clip(rng, 10, 1)
    lm_nan = lm.copy()
    lm_nan[0, 0] = np.nan  # sonlu olmayan nokta eksik sayılmalı
    path = tmp_path / "clip.npz"
    np.savez_compressed(path, normalized=lm_nan, normalized_mask=mk, raw=lm, mask=mk)
    out_lm, out_mk = load_npz_clip(path)
    assert not out_mk[0, 0] and np.all(out_lm[0, 0] == 0.0)
    ds = NpzClipDataset([path], [1])
    item = ds[0]
    assert item["landmarks"].shape == (10, 55, 3) and int(item["label"]) == 1


def raw_clip(t: int = 12):
    """Omuzları geçerli, normalize edilmemiş ham klip (batch.py biçimi)."""
    rng = np.random.default_rng(4)
    lm = rng.uniform(0.2, 0.8, size=(t, 55, 3)).astype(np.float32)
    lm[:, 5, 0], lm[:, 6, 0] = 0.6, 0.4  # sol omuz x > sağ omuz x
    lm[:, 5, 1] = lm[:, 6, 1] = 0.5
    return lm, np.ones((t, 55), dtype=bool)


def test_npz_raw_landmarks_are_normalized_with_aspect_ratio(tmp_path) -> None:
    lm, mk = raw_clip()
    path = tmp_path / "raw.npz"
    np.savez_compressed(path, landmarks=lm, mask=mk, aspect_ratio=np.float64(0.5625))
    got_lm, got_mk = load_npz_clip(path)
    exp_lm, exp_mk = normalize_sequence(lm, mk, aspect_ratio=0.5625)
    np.testing.assert_allclose(got_lm, exp_lm.astype(np.float32), atol=1e-6)
    np.testing.assert_array_equal(got_mk, exp_mk)
    assert not np.allclose(got_lm, lm)  # ham değer sessizce geçmemeli


def test_npz_raw_landmarks_without_aspect_ratio_raise(tmp_path) -> None:
    lm, mk = raw_clip()
    path = tmp_path / "raw_no_aspect.npz"
    np.savez_compressed(path, landmarks=lm, mask=mk)
    with pytest.raises(ValueError, match="aspect_ratio"):
        load_npz_clip(path)


def test_npz_normalized_key_takes_precedence(tmp_path) -> None:
    lm, mk = raw_clip()
    norm, norm_mask = normalize_sequence(lm, mk)
    path = tmp_path / "both.npz"
    np.savez_compressed(path, normalized=norm.astype(np.float32), mask=mk, landmarks=lm)
    got, _ = load_npz_clip(path)
    np.testing.assert_allclose(got, norm.astype(np.float32), atol=1e-6)


def test_augment_config_validates_bounds() -> None:
    for bad in (
        dict(scale_range=-0.1), dict(scale_range=1.0), dict(rotation_deg=200.0),
        dict(speed_range=1.0), dict(min_crop_ratio=0.0), dict(min_crop_ratio=1.5),
        dict(joint_drop_prob=1.2), dict(frame_drop_prob=-0.1), dict(min_frames=0),
    ):
        with pytest.raises(ValueError):
            AugmentConfig(**bad)


# --- Mimariler --------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arch", ARCHS)
def test_forward_shapes(arch: str, device: str) -> None:
    set_seed(0)
    model = build_model(small_config(arch)).to(device).eval()
    assert isinstance(model, SignBiLSTM if arch == "bilstm" else SignTransformer)
    batch = batch_from([7, 20, 3, 11])
    with torch.no_grad():
        logits = model(batch["landmarks"].to(device), batch["mask"].to(device), batch["pad_mask"].to(device))
    assert logits.shape == (4, len(LABELS))
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("arch", ARCHS)
def test_padding_does_not_change_output(arch: str) -> None:
    set_seed(0)
    model = build_model(small_config(arch)).eval()
    batch = batch_from([6, 15])
    with torch.no_grad():
        padded = model(batch["landmarks"], batch["mask"], batch["pad_mask"])[0]
        alone = model(batch["landmarks"][:1, :6], batch["mask"][:1, :6], None)[0]
    torch.testing.assert_close(padded, alone, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch", ARCHS)
def test_all_false_mask_nan_and_full_padding_are_safe(arch: str) -> None:
    set_seed(0)
    model = build_model(small_config(arch)).eval()
    lm = torch.randn(3, 8, 55, 3)
    lm[0, 2, 5] = float("nan")
    lm[1, :, :, 0] = float("inf")
    mask = torch.ones(3, 8, 55, dtype=torch.bool)
    mask[2] = False  # hiç nokta yok
    pad = torch.zeros(3, 8, dtype=torch.bool)
    pad[1] = True  # tamamen dolgu
    with torch.no_grad():
        out = model(lm, mask, pad)
    assert torch.isfinite(out).all()
    # NaN noktası maskesiz sayılır: değeri ne olursa olsun çıktı aynı.
    lm2 = lm.clone()
    lm2[0, 2, 5] = 123.0
    mask2 = mask.clone()
    mask2[0, 2, 5] = False
    with torch.no_grad():
        torch.testing.assert_close(model(lm2, mask2, pad)[0], out[0])


@pytest.mark.parametrize("arch", ARCHS)
def test_velocity_feature_can_be_disabled(arch: str) -> None:
    model = build_model(small_config(arch, use_velocity=False)).eval()
    assert model.features.in_dim == 55 * 3 + 55
    batch = batch_from([5, 8])
    with torch.no_grad():
        assert model(batch["landmarks"], batch["mask"], batch["pad_mask"]).shape == (2, len(LABELS))


def test_model_config_validation_and_round_trip() -> None:
    cfg = small_config("transformer")
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        ModelConfig(arch="gru")
    with pytest.raises(ValueError):
        ModelConfig(arch="transformer", d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({**cfg.to_dict(), "bogus": 1})


# --- Kalibrasyon -----------------------------------------------------------


def test_temperature_scaler_recovers_overconfidence() -> None:
    rng = np.random.default_rng(0)
    n, c = 4000, 6
    true_logits = rng.normal(0.0, 1.5, size=(n, c))
    probs = softmax_np(true_logits)
    labels = np.array([rng.choice(c, p=p) for p in probs])
    overconfident = true_logits * 3.0
    scaler = TemperatureScaler()
    t = scaler.fit(overconfident, labels)
    assert t == pytest.approx(3.0, rel=0.1)
    ece_before = expected_calibration_error(softmax_np(overconfident), labels)
    ece_after = expected_calibration_error(softmax_np(overconfident / t), labels)
    assert ece_after < ece_before
    assert ece_after < 0.03
    out = scaler(torch.tensor(overconfident[:2], dtype=torch.float32))
    torch.testing.assert_close(out, torch.tensor(overconfident[:2] / t, dtype=torch.float32), rtol=1e-4, atol=1e-5)


def test_ece_known_values() -> None:
    probs = np.array([[0.9, 0.1]] * 10)
    assert expected_calibration_error(probs, np.zeros(10, dtype=int)) == pytest.approx(0.1)
    assert expected_calibration_error(np.eye(3), np.arange(3)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        expected_calibration_error(np.zeros((0, 2)), np.zeros(0, dtype=int))


def test_threshold_sweep_matches_recognizer_filter() -> None:
    # Sınıf 0 güçlü ama senaryoda yok: Recognizer gibi 1 ve 2 arasında yeniden dağılır.
    logits = np.array([[5.0, 2.0, 0.0], [0.0, 0.0, 3.0], [5.0, 0.0, 0.0]])
    labels = np.array([1, 2, 0])
    points = sweep_thresholds(logits, labels, class_ids=[1, 2], thresholds=[0.5, 0.9, 0.99])
    assert [p.total for p in points] == [2, 2, 2]  # etiketi 0 olan örnek atılır
    p_first = softmax_np(np.array([2.0, 0.0]))[0]
    assert points[0].coverage == 1.0 and points[0].selective_accuracy == 1.0
    assert points[2].accepted == sum(c >= 0.99 for c in (p_first, softmax_np(np.array([0.0, 3.0]))[1]))
    best = select_threshold(points, target_accuracy=0.95)
    assert best is not None and best.threshold == 0.5
    assert select_threshold(points, target_accuracy=1.1) is None


# --- Eğitim, checkpoint ve uçtan uca ------------------------------------------


def run_smoke(arch: str, out_dir, seed: int = 0, epochs: int = 2):
    train_ds = synthetic_dataset(32, seed=seed, augment=AugmentConfig())
    val_ds = synthetic_dataset(16, seed=seed + 100)
    cfg = small_config(arch)
    tcfg = TrainConfig(seed=seed, epochs=epochs, batch_size=8, lr=3e-3, patience=5, device="cpu")
    return train(cfg, tcfg, train_ds, val_ds, LABELS, out_dir, experiment_name=f"smoke-{arch}")


@pytest.mark.parametrize("arch", ARCHS)
def test_smoke_training_writes_checkpoint_and_summary(arch: str, tmp_path) -> None:
    result = run_smoke(arch, tmp_path / arch)
    assert result.checkpoint_path.exists() and result.checkpoint_path.parent == tmp_path / arch
    assert len(result.history) == 2
    assert all(np.isfinite(h.train_loss) and np.isfinite(h.val_loss) for h in result.history)
    assert result.temperature > 0
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["model_config"]["arch"] == arch
    assert summary["train_config"]["seed"] == 0
    assert summary["epochs_run"] == 2 and summary["best_epoch"] in (1, 2)
    for key in ("ece_before", "ece_after", "temperature", "val_acc"):
        assert key in summary["metrics"]
    assert summary["environment"]["device"] == "cpu"
    ckpt = load_checkpoint(result.checkpoint_path)
    assert ckpt["labels"] == list(LABELS)
    assert ckpt["temperature"] == pytest.approx(result.temperature)


def test_training_is_reproducible_with_fixed_seed(tmp_path) -> None:
    a = run_smoke("transformer", tmp_path / "a", seed=5)
    b = run_smoke("transformer", tmp_path / "b", seed=5)
    assert [h.train_loss for h in a.history] == [h.train_loss for h in b.history]
    assert [h.val_loss for h in a.history] == [h.val_loss for h in b.history]
    assert a.temperature == b.temperature


@pytest.mark.parametrize("arch", ARCHS)
def test_checkpoint_round_trip_gives_identical_logits(arch: str, tmp_path) -> None:
    set_seed(1)
    cfg = small_config(arch)
    model = build_model(cfg).eval()
    path = save_checkpoint(tmp_path / "m.pt", model, cfg, LABELS, temperature=2.0)
    predictor = TorchSignPredictor.from_checkpoint(path)
    lm, mk = make_clip(np.random.default_rng(2), 17, 1)
    with torch.no_grad():
        expected = model(torch.from_numpy(lm)[None], torch.from_numpy(mk)[None])[0].numpy() / 2.0
    got = predictor.predict_logits(lm, mk)
    assert got.dtype == np.float32 and got.shape == (len(LABELS),)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("arch", ARCHS)
def test_predictor_runs_with_default_model_size(arch: str) -> None:
    # Küçük test modelleri hatayı göstermiyordu: macOS arm64 + torch 2.16'da
    # yalnızca gerçek boyuttaki LSTM "could not create a primitive" veriyordu.
    predictor = TorchSignPredictor(build_model(ModelConfig(arch=arch, num_classes=44)), range(44))
    lm, mk = make_clip(np.random.default_rng(0), 40, 0)
    assert np.isfinite(predictor.predict_logits(lm, mk)).all()


def test_predictor_validates_input_and_resamples_long_clips() -> None:
    cfg = small_config("transformer", max_frames=16)
    predictor = TorchSignPredictor(build_model(cfg), LABELS)
    lm, mk = make_clip(np.random.default_rng(0), 50, 0)  # max_frames'ten uzun
    assert predictor.predict_logits(lm, mk).shape == (len(LABELS),)
    with pytest.raises(ValueError):
        predictor.predict_logits(np.zeros((5, 54, 3)), np.ones((5, 54), dtype=bool))
    with pytest.raises(ValueError):
        predictor.predict_logits(np.zeros((0, 55, 3)), np.ones((0, 55), dtype=bool))
    with pytest.raises(ValueError):
        TorchSignPredictor(build_model(cfg), LABELS[:2])


@pytest.mark.parametrize("arch", ARCHS)
def test_recognizer_end_to_end_with_trained_checkpoint(arch: str, tmp_path) -> None:
    result = run_smoke(arch, tmp_path / arch)
    predictor = TorchSignPredictor.from_checkpoint(result.checkpoint_path)
    assert isinstance(predictor, SignPredictor)
    scenario = Scenario("hospital", ("merhaba", "doktor", "ağrı"), threshold=0.3)
    rec = Recognizer(predictor, [scenario])
    lm, mk = make_clip(np.random.default_rng(9), 25, 1)
    for name in (GENERAL_SCENARIO, "hospital"):
        pred = rec.predict(lm, mk, name)
        assert pred.status in ("recognized", "repeat")
        assert 0.0 < pred.confidence <= 1.0
        assert pred.model_ms >= 0.0
        payload = pred.to_json()
        assert payload["scenario"] == name
    hospital = rec.predict(lm, mk, "hospital")
    assert {label for label, _ in hospital.top_k} <= set(scenario.labels)


def test_select_device_respects_preference(monkeypatch) -> None:
    monkeypatch.delenv("ELCI_DEVICE", raising=False)
    assert select_device("cpu").type == "cpu"
    monkeypatch.setenv("ELCI_DEVICE", "cpu")
    assert select_device().type == "cpu"
    monkeypatch.delenv("ELCI_DEVICE")
    if torch.cuda.is_available():
        expected = "cuda"
    else:
        expected = "mps" if torch.backends.mps.is_available() else "cpu"
    assert select_device("auto").type == expected


def test_train_rejects_invalid_setup(tmp_path) -> None:
    ds = synthetic_dataset(8, seed=0)
    empty = LandmarkClipDataset([], [])
    cfg = small_config("bilstm")
    with pytest.raises(ValueError):
        train(cfg, TrainConfig(epochs=0, device="cpu"), ds, ds, LABELS, tmp_path / "a")
    with pytest.raises(ValueError):
        train(cfg, TrainConfig(epochs=1, device="cpu"), empty, ds, LABELS, tmp_path / "b")
    with pytest.raises(ValueError):
        train(cfg, TrainConfig(epochs=1, device="cpu"), ds, empty, LABELS, tmp_path / "c")


def test_train_raises_when_no_valid_best_epoch_and_keeps_old_checkpoint(tmp_path, monkeypatch) -> None:
    out = tmp_path / "run"
    first = run_smoke("bilstm", out)
    before = first.checkpoint_path.read_bytes()
    # Doğrulama kaybı hep NaN: hiçbir epoch "en iyi" sayılmamalı.
    import src.models.trainer as trainer_mod

    real = trainer_mod._run_epoch

    def nan_val(model, loader, device, loss_fn, optimizer, grad_clip):
        loss, acc = real(model, loader, device, loss_fn, optimizer, grad_clip)
        return (loss, acc) if optimizer is not None else (float("nan"), acc)

    monkeypatch.setattr(trainer_mod, "_run_epoch", nan_val)
    train_ds = synthetic_dataset(16, seed=0)
    val_ds = synthetic_dataset(8, seed=1)
    tcfg = TrainConfig(seed=0, epochs=2, batch_size=8, device="cpu")
    with pytest.raises(RuntimeError, match="no valid best epoch"):
        train(small_config("bilstm"), tcfg, train_ds, val_ds, LABELS, out)
    assert first.checkpoint_path.read_bytes() == before


def test_save_checkpoint_is_atomic_and_leaves_no_temp_files(tmp_path) -> None:
    cfg = small_config("bilstm")
    model = build_model(cfg)
    path = save_checkpoint(tmp_path / "m.pt", model, cfg, LABELS)
    save_checkpoint(path, model, cfg, LABELS, temperature=1.5)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.pt"]
    assert load_checkpoint(path)["temperature"] == 1.5


def test_temperature_scaler_falls_back_when_optimizer_diverges() -> None:
    scaler = TemperatureScaler()
    # Tüm örnekler tek sınıf ve sonsuza yakın ayrım: sonuç yine sonlu ve pozitif olmalı.
    logits = np.tile(np.array([[1e6, 0.0, 0.0]]), (5, 1))
    t = scaler.fit(logits, np.zeros(5, dtype=int))
    assert np.isfinite(t) and t > 0
