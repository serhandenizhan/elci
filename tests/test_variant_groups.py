"""Ayrı tutulan işaret varyantları: modelde ayrı sınıf, kullanıcıya tek kelime."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from src.api.inference import Recognizer, Scenario, scenarios_for_model
from src.extraction.bosphorus_manifest import ManifestError, apply_variant_groups

GROUPS = "label_tr,class_ids\nElma,9001\nElma,9002\nKapı,9010\nKapı,9011 9012\n"


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video_path", "label", "signer_id", "sample_id"])
        for class_id, label in rows:
            writer.writerow(["v.mp4", label, "User_2", f"{class_id}_User_2_001"])


def labels_after(tmp_path, rows, groups=GROUPS):
    (tmp_path / "g.csv").write_text(groups, encoding="utf-8")
    write_manifest(tmp_path / "in.csv", rows)
    apply_variant_groups(tmp_path / "in.csv", tmp_path / "g.csv", tmp_path / "out.csv")
    with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as fh:
        return [r["label"] for r in csv.DictReader(fh)]


def test_split_words_get_one_model_class_per_group(tmp_path):
    rows = [("9001", "Elma"), ("9002", "Elma"), ("9010", "Kapı"),
            ("9011", "Kapı"), ("9012", "Kapı"), ("9020", "Su")]
    assert labels_after(tmp_path, rows) == [
        "Elma_9001", "Elma_9002", "Kapı_9010", "Kapı_9011", "Kapı_9011", "Su"]


@pytest.mark.parametrize("rows, groups, message", [
    ([("9009", "Elma")], GROUPS, "9009"),                       # grupta olmayan varyant
    ([("9001", "Kapı")], GROUPS, "9001"),                          # sınıf başka kelimeye ait
    ([("9001", "Elma")], GROUPS + "Kapı,9001\n", "9001"),       # sınıf iki grupta
])
def test_inconsistent_groups_are_rejected(tmp_path, rows, groups, message):
    with pytest.raises(ManifestError, match=message):
        labels_after(tmp_path, rows, groups)


class Fixed:
    labels = ["Elma_9001", "Elma_9002", "Kapı"]

    def predict_logits(self, landmarks, mask):
        return np.log(np.array([0.35, 0.35, 0.3]))


def test_server_shows_one_word_and_adds_the_variant_probabilities():
    scenarios = scenarios_for_model([Scenario("hospital", ("elma", "Kapı"), 0.6)], Fixed.labels)
    assert scenarios[0].labels == ("Elma", "Kapı")
    recognizer = Recognizer(Fixed(), scenarios)
    assert recognizer.scenarios["general"].labels == ("Elma", "Kapı")
    for name in ("general", "hospital"):
        result = recognizer.predict(np.zeros((1, 55, 3)), np.ones((1, 55), bool), name)
        assert result.label == "Elma"
        assert result.confidence == pytest.approx(0.7)
        assert [label for label, _ in result.top_k] == ["Elma", "Kapı"]


# --- Eğitim raporu: kelime bazında doğruluk ---------------------------------

def test_word_accuracy_does_not_count_a_variant_mixup_as_an_error():
    evaluate_test = pytest.importorskip("src.models.run_training").evaluate_test
    names = ["Elma_9001", "Elma_9002", "Kapı"]
    # 1: diğer varyanta gider; 2: tek sınıfta Kapı önde ama Elma toplamı büyük; 3: doğru
    probs = np.array([[0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.1, 0.1, 0.8]])
    result = evaluate_test(np.log(probs), np.array([0, 0, 2]), 1.0, names, ece_bins=10)
    assert result["top1"] == pytest.approx(1 / 3)
    assert result["word_top1"] == 1.0
    assert result["macro_word_top1"] == 1.0
    assert result["word_top5"] == 1.0


def test_word_accuracy_equals_class_accuracy_without_variants():
    evaluate_test = pytest.importorskip("src.models.run_training").evaluate_test
    logits = np.random.default_rng(0).normal(size=(40, 7))
    labels = np.random.default_rng(1).integers(0, 7, size=40)
    result = evaluate_test(logits, labels, 1.3, [f"k{i}" for i in range(7)], ece_bins=10)
    for name in ("top1", "top5", "macro_top1"):
        assert result[f"word_{name}" if name != "macro_top1" else "macro_word_top1"] == pytest.approx(result[name])
