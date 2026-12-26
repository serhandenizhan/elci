"""config/scenarios.json yükleme ve modele göre süzme testleri."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import inference
from src.api.app import create_app
from src.api.inference import (
    GENERAL_SCENARIO,
    SCENARIOS_PATH,
    SCENARIOS_PATH_ENV,
    DummyPredictor,
    Scenario,
    ScenarioConfigError,
    default_recognizer,
    load_scenarios,
    scenarios_for_model,
    scenarios_path_from_env,
)

CONFIG = {
    "hospital": {"threshold": 0.7, "labels": ["doktor", "ağrı", "evet"]},
    "pharmacy": {"threshold": 0.5, "labels": ["evet", "ilaç"]},
}


def write(tmp_path, data) -> Path:
    path = tmp_path / "scenarios.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def use_model(monkeypatch, tmp_path):
    """torch olmadan, verilen etiketleri bilen bir modeli "eğitilmiş" gibi yükletir."""

    class Trained(DummyPredictor):
        pass

    def install(labels):
        monkeypatch.setattr(inference, "load_trained_predictor", lambda path: Trained(labels))
        return tmp_path / "best.pt"

    return install


def test_repo_config_is_valid() -> None:
    names = [s.name for s in load_scenarios(SCENARIOS_PATH)]
    assert names == ["hospital", "pharmacy"]
    assert default_recognizer().scenario_names() == [GENERAL_SCENARIO, *names]


def test_load_scenarios(tmp_path) -> None:
    assert load_scenarios(write(tmp_path, CONFIG)) == (
        Scenario("hospital", ("doktor", "ağrı", "evet"), 0.7),
        Scenario("pharmacy", ("evet", "ilaç"), 0.5),
    )


def test_scenarios_endpoint_returns_the_file(tmp_path) -> None:
    rec = default_recognizer(scenarios_path=write(tmp_path, CONFIG))
    data = TestClient(create_app(web_dir=None, recognizer=rec)).get("/scenarios").json()
    assert data["placeholder_model"] is True
    general, *rest = data["scenarios"]
    # Sahte modelin sınıfları dosyadaki etiketlerin tekrarsız birleşimidir.
    assert general["labels"] == ["doktor", "ağrı", "evet", "ilaç"]
    assert {s["name"]: {"threshold": s["threshold"], "labels": s["labels"]} for s in rest} == CONFIG


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ("{not json", "could not read"),
        ([], "non-empty object"),
        ({}, "non-empty object"),
        ({"general": {"threshold": 0.6, "labels": ["a"]}}, "reserved"),
        ({" ": {"threshold": 0.6, "labels": ["a"]}}, "reserved"),
        ({"s": ["a"]}, "exactly the keys"),
        ({"s": {"labels": ["a"]}}, "exactly the keys"),
        ({"s": {"treshold": 0.6, "labels": ["a"]}}, "exactly the keys"),
        ({"s": {"threshold": 0, "labels": ["a"]}}, "threshold"),
        ({"s": {"threshold": 60, "labels": ["a"]}}, "threshold"),
        ({"s": {"threshold": True, "labels": ["a"]}}, "threshold"),
        ({"s": {"threshold": "0.6", "labels": ["a"]}}, "threshold"),
        ('{"s": {"threshold": NaN, "labels": ["a"]}}', "threshold"),
        ({"s": {"threshold": 0.6, "labels": []}}, "non-empty list"),
        ({"s": {"threshold": 0.6, "labels": "abc"}}, "non-empty list"),
        ({"s": {"threshold": 0.6, "labels": ["a", ""]}}, "non-empty list"),
        ({"s": {"threshold": 0.6, "labels": ["a", 1]}}, "non-empty list"),
        ({"s": {"threshold": 0.6, "labels": ["a", "a"]}}, "unique"),
    ],
)
def test_invalid_config_rejected(tmp_path, data, match) -> None:
    with pytest.raises(ScenarioConfigError, match=match):
        load_scenarios(write(tmp_path, data))


def test_missing_config_rejected(tmp_path) -> None:
    with pytest.raises(ScenarioConfigError, match="could not read"):
        load_scenarios(tmp_path / "nope.json")


def test_unknown_labels_are_skipped_with_a_warning(tmp_path, use_model, caplog) -> None:
    model = use_model(("evet", "doktor", "ilaç"))
    with caplog.at_level(logging.WARNING, logger=inference.__name__):
        rec = default_recognizer(model, write(tmp_path, CONFIG))
    assert rec.scenarios["hospital"] == Scenario("hospital", ("doktor", "evet"), 0.7)
    assert rec.scenarios["pharmacy"].labels == ("evet", "ilaç")
    skipped = [r.getMessage() for r in caplog.records if "skipping" in r.getMessage()]
    assert skipped == ["Scenario 'hospital': skipping 1 of 3 labels unknown to the model: ağrı"]


def test_empty_scenario_is_removed(tmp_path, use_model, caplog) -> None:
    model = use_model(("ilaç", "su"))
    with caplog.at_level(logging.WARNING, logger=inference.__name__):
        rec = default_recognizer(model, write(tmp_path, CONFIG))
    # Senaryolarda olmayan model sınıfı ("su") yalnızca genel listede görünür.
    assert rec.scenario_names() == [GENERAL_SCENARIO, "pharmacy"]
    assert rec.scenarios[GENERAL_SCENARIO].labels == ("ilaç", "su")
    assert "Scenario 'hospital' removed" in caplog.text


def test_model_without_any_scenario_label_keeps_general() -> None:
    assert scenarios_for_model([Scenario("s", ("a",))], ("x", "y")) == []


def test_scenarios_path_from_env(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(SCENARIOS_PATH_ENV, raising=False)
    assert scenarios_path_from_env() == SCENARIOS_PATH
    monkeypatch.setenv(SCENARIOS_PATH_ENV, "  ")
    assert scenarios_path_from_env() == SCENARIOS_PATH
    monkeypatch.setenv(SCENARIOS_PATH_ENV, str(tmp_path / "real.json"))
    assert scenarios_path_from_env() == tmp_path / "real.json"


def test_labels_match_the_model_ignoring_turkish_case() -> None:
    scenario = Scenario("s", ("hastane", "ilaç", "ışık", "Ağrı", "ağrı"))
    (kept,) = scenarios_for_model([scenario], ("Hastane", "İlaç", "Işık", "Ağrı"))
    # Modelin yazımı kullanılır ve aynı sınıfa düşen iki satır teke iner.
    assert kept.labels == ("Hastane", "İlaç", "Işık", "Ağrı")


def test_dotted_and_dotless_i_stay_different_and_exact_match_wins() -> None:
    assert scenarios_for_model([Scenario("s", ("sinir",))], ("Sınır",)) == []
    (kept,) = scenarios_for_model([Scenario("s", ("hasta",))], ("Hasta", "hasta"))
    assert kept.labels == ("hasta",)
