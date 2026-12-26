"""ELCI_MODEL_PATH ile eğitilmiş model yükleme testleri.

torch gerektirmeyen testler her ortamda, checkpoint testleri torch varsa çalışır.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.inference import (
    GENERAL_SCENARIO,
    MODEL_PATH_ENV,
    DummyPredictor,
    ModelLoadError,
    default_recognizer,
    model_path_from_env,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("merhaba", "doktor", "ilaç", "ağrı")


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    """Eğitilmemiş küçük model; yalnızca yükleme yolunu denemek için."""
    pytest.importorskip("torch")
    from src.models.architectures import ModelConfig, build_model
    from src.models.trainer import save_checkpoint

    cfg = ModelConfig(
        arch="bilstm", num_classes=len(LABELS), d_model=16, lstm_hidden=8, lstm_layers=1
    )
    return save_checkpoint(tmp_path / "best.pt", build_model(cfg), cfg, LABELS, temperature=1.5)


def import_app(model_path: str | None, code: str = "import src.api.app") -> subprocess.CompletedProcess:
    """uvicorn'un yaptığı gibi src.api.app modülünü temiz bir süreçte içe aktarır."""
    env = {k: v for k, v in os.environ.items() if k not in (MODEL_PATH_ENV, "ELCI_RECORD_DIR", "ELCI_SCENARIOS_PATH")}
    if model_path is not None:
        env[MODEL_PATH_ENV] = model_path
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )


def test_model_path_from_env(monkeypatch) -> None:
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    assert model_path_from_env() is None
    monkeypatch.setenv(MODEL_PATH_ENV, "  ")
    assert model_path_from_env() is None
    monkeypatch.setenv(MODEL_PATH_ENV, "/models/best.pt")
    assert model_path_from_env() == Path("/models/best.pt")


def test_without_path_placeholder_model_is_used() -> None:
    assert isinstance(default_recognizer().predictor, DummyPredictor)


@pytest.mark.parametrize("name", ["missing.pt", "."])
def test_missing_file_is_an_error(tmp_path, name: str) -> None:
    with pytest.raises(ModelLoadError, match="model file not found"):
        default_recognizer(tmp_path / name)


def test_missing_torch_is_explained(tmp_path, monkeypatch) -> None:
    path = tmp_path / "best.pt"
    path.write_bytes(b"x")
    # sys.modules'ta None olan modülün import'u ImportError verir.
    monkeypatch.setitem(sys.modules, "src.models.predictor", None)
    with pytest.raises(ModelLoadError, match="requirements-ml.txt"):
        default_recognizer(path)


def test_corrupt_file_is_an_error(tmp_path) -> None:
    pytest.importorskip("torch")
    path = tmp_path / "best.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelLoadError, match="could not load model"):
        default_recognizer(path)


def test_checkpoint_with_wrong_content_is_an_error(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    path = tmp_path / "best.pt"
    for payload in ({"version": 999}, {"version": 1}, [1, 2]):
        torch.save(payload, path)
        with pytest.raises(ModelLoadError, match="could not load model"):
            default_recognizer(path)


def test_trained_checkpoint_is_loaded_and_predicts(checkpoint) -> None:
    rec = default_recognizer(checkpoint)
    assert not isinstance(rec.predictor, DummyPredictor)
    assert rec.labels == LABELS
    assert rec.predictor.temperature == 1.5
    rng = np.random.default_rng(0)
    pred = rec.predict(
        rng.normal(size=(20, 55, 3)).astype(np.float32), np.ones((20, 55), dtype=bool),
        GENERAL_SCENARIO,
    )
    assert pred.top_k[0][0] in LABELS and 0.0 < pred.confidence <= 1.0


def test_api_serves_trained_labels(checkpoint) -> None:
    client = TestClient(create_app(web_dir=None, recognizer=default_recognizer(checkpoint)))
    scenarios = client.get("/scenarios").json()["scenarios"]
    assert scenarios[0]["name"] == GENERAL_SCENARIO
    assert scenarios[0]["labels"] == list(LABELS)


def test_server_module_uses_env_model(checkpoint) -> None:
    code = (
        "from fastapi.testclient import TestClient; from src.api.app import app; "
        "print(TestClient(app).get('/scenarios').json()['scenarios'][0]['num_labels'])"
    )
    result = import_app(str(checkpoint), code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(len(LABELS))


def test_server_does_not_start_with_bad_path(tmp_path) -> None:
    result = import_app(str(tmp_path / "missing.pt"))
    assert result.returncode != 0
    assert "model file not found" in result.stderr


def test_torch_is_not_imported_without_model_path() -> None:
    result = import_app(None, "import sys, src.api.app; print('torch' in sys.modules)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
