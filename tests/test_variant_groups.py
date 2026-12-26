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
