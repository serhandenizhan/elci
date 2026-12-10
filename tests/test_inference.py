"""Recognizer testleri: senaryo filtresi, güven eşiği ve model sözleşmesi."""

from __future__ import annotations

import numpy as np
import pytest

from src.api.inference import (
    GENERAL_SCENARIO,
    PLACEHOLDER_LABELS,
    PLACEHOLDER_SCENARIOS,
    DummyPredictor,
    Recognizer,
    Scenario,
    default_recognizer,
)

LABELS = ("a", "b", "c", "d")


class FixedPredictor:
    """Her çağrıda verilen logit'leri döner; aldığı girdiyi saklar."""

    def __init__(self, logits, labels=LABELS):
        self.labels = labels
        self.logits = np.asarray(logits, dtype=np.float64)
        self.calls = []

    def predict_logits(self, landmarks, mask):
        self.calls.append((landmarks.shape, mask.shape))
        return self.logits


def clip(t: int = 10):
    return np.zeros((t, 55, 3), dtype=np.float32), np.ones((t, 55), dtype=bool)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def test_general_scenario_uses_all_classes() -> None:
    logits = [2.0, 1.0, 0.0, -1.0]
    rec = Recognizer(FixedPredictor(logits), [], general_threshold=0.5)
    pred = rec.predict(*clip(), GENERAL_SCENARIO)
    probs = softmax(np.array(logits))
    assert pred.status == "recognized"
    assert pred.label == "a"
    assert pred.confidence == pytest.approx(probs[0])
    assert [l for l, _ in pred.top_k] == ["a", "b", "c"]
    assert sum(p for _, p in pred.top_k) < 1.0


def test_scenario_filter_renormalizes_over_subset() -> None:
    # "a" en güçlü ama senaryoda yok: c ve d arasında yeniden dağılır.
    logits = [5.0, 0.0, 1.0, 0.0]
    rec = Recognizer(FixedPredictor(logits), [Scenario("s", ("c", "d"), threshold=0.5)])
    pred = rec.predict(*clip(), "s")
    assert pred.label == "c"
    assert pred.confidence == pytest.approx(softmax(np.array([1.0, 0.0]))[0])
    assert {l for l, _ in pred.top_k} == {"c", "d"}
    assert sum(p for _, p in pred.top_k) == pytest.approx(1.0)


def test_low_confidence_returns_repeat() -> None:
    rec = Recognizer(FixedPredictor([0.1, 0.0, 0.0, 0.0]), [], general_threshold=0.6)
    pred = rec.predict(*clip(), GENERAL_SCENARIO)
    assert pred.status == "repeat"
    assert pred.label is None
    assert pred.top_k[0][0] == "a"  # aday yine de raporlanır


def test_per_scenario_threshold() -> None:
    logits = [0.0, 0.0, 2.0, 0.0]
    rec = Recognizer(
        FixedPredictor(logits),
        [Scenario("strict", ("c", "d"), threshold=0.95), Scenario("loose", ("c", "d"), threshold=0.5)],
    )
    assert rec.predict(*clip(), "strict").status == "repeat"
    assert rec.predict(*clip(), "loose").status == "recognized"


def test_predictor_receives_clip_unchanged() -> None:
    pred = FixedPredictor([1, 0, 0, 0])
    Recognizer(pred, []).predict(*clip(37), GENERAL_SCENARIO)
    assert pred.calls == [((37, 55, 3), (37, 55))]


def test_to_json_shape() -> None:
    rec = Recognizer(FixedPredictor([3.0, 0.0, 0.0, 0.0]), [])
    data = rec.predict(*clip(), GENERAL_SCENARIO).to_json()
    assert set(data) == {"status", "label", "confidence", "top_k", "scenario", "model_ms"}
    assert data["top_k"][0] == {"label": "a", "confidence": data["confidence"]}


@pytest.mark.parametrize(
    "scenarios, match",
    [
        ([Scenario("s", ("a", "zzz"))], "unknown to the model"),
        ([Scenario("s", ())], "empty"),
        ([Scenario("s", ("a",)), Scenario("s", ("b",))], "duplicate"),
        ([Scenario(GENERAL_SCENARIO, ("a",))], "duplicate"),
        ([Scenario("s", ("a",), threshold=0.0)], "threshold"),
    ],
)
def test_invalid_scenarios_rejected(scenarios, match) -> None:
    with pytest.raises(ValueError, match=match):
        Recognizer(FixedPredictor([0, 0, 0, 0]), scenarios)


def test_duplicate_labels_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        Recognizer(FixedPredictor([0, 0], labels=("a", "a")), [])


def test_object_without_contract_rejected() -> None:
    with pytest.raises(TypeError):
        Recognizer(object(), [])


@pytest.mark.parametrize(
    "logits, match",
    [([1.0, 2.0], "shape"), ([0.0, np.nan, 0.0, 0.0], "non-finite")],
)
def test_bad_model_output_raises(logits, match) -> None:
    rec = Recognizer(FixedPredictor([0, 0, 0, 0]), [])
    rec.predictor.logits = np.asarray(logits)
    with pytest.raises(ValueError, match=match):
        rec.predict(*clip(), GENERAL_SCENARIO)


def test_unknown_scenario_raises() -> None:
    with pytest.raises(KeyError):
        Recognizer(FixedPredictor([0, 0, 0, 0]), []).predict(*clip(), "nope")


def test_dummy_predictor_is_deterministic_and_varied() -> None:
    dummy = DummyPredictor()
    rng = np.random.default_rng(0)
    clips = [(rng.normal(size=(20, 55, 3)).astype(np.float32), np.ones((20, 55), bool)) for _ in range(30)]
    first = [dummy.predict_logits(*c) for c in clips]
    again = [dummy.predict_logits(*c) for c in clips]
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    assert all(l.shape == (len(PLACEHOLDER_LABELS),) for l in first)
    # Hem tanınan hem "repeat" sonuçları üretebilmeli.
    rec = default_recognizer()
    statuses = {rec.predict(*c, GENERAL_SCENARIO).status for c in clips}
    assert statuses == {"recognized", "repeat"}


def test_placeholder_scenarios_are_valid() -> None:
    rec = default_recognizer()
    assert rec.scenario_names() == [GENERAL_SCENARIO] + [s.name for s in PLACEHOLDER_SCENARIOS]


def test_recognizer_init_validates_empty_labels_threshold_and_top_k() -> None:
    with pytest.raises(ValueError, match="empty"):
        Recognizer(FixedPredictor([], labels=()), [])
    for bad_thr in (0.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="general_threshold"):
            Recognizer(FixedPredictor([0, 0], labels=("a", "b")), [], general_threshold=bad_thr)
    for bad_k in (0, -1, True):
        with pytest.raises(ValueError, match="top_k"):
            Recognizer(FixedPredictor([0, 0], labels=("a", "b")), [], top_k=bad_k)
    with pytest.raises(ValueError, match="threshold"):
        Recognizer(FixedPredictor([0, 0], labels=("a", "b")), [Scenario("s", ("a",), threshold=float("nan"))])
