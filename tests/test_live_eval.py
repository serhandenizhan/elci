"""live_eval: kaydedilmiş oturumu bilinen işaret sırasıyla puanlama."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.api import live_eval
from src.api.inference import MODEL_PATH_ENV, SCENARIOS_PATH_ENV, Recognizer, Scenario
from src.api.live_eval import find_attempts, main, parse_config, resolve_signs, score, totals_table
from src.api.segment_replay import Session
from src.api.segmenter import LIVE_CONFIG
from tests.test_segment_replay import STEP, hand_frame, resting_hands_session

LABELS = ("Elma", "Kapı", "Işık")


class Scripted:
    """Sırayla verilen sınıfı döner; None düşük güven demektir."""

    labels = LABELS

    def __init__(self, answers):
        self.answers = list(answers)

    def predict_logits(self, landmarks, mask):
        answer = self.answers.pop(0)
        logits = np.zeros(len(LABELS))
        if answer is not None:
            logits[LABELS.index(answer)] = 10.0
        return logits


def recognizer(*answers) -> Recognizer:
    return Recognizer(Scripted(answers), [Scenario("hospital", LABELS, 0.6)])


def session_from(steps) -> Session:
    frames, x = [], 0.0
    for step in steps:
        x += step
        frames.append(hand_frame(x))
    ts = 1_000_000 + np.arange(len(frames), dtype=np.int64) * STEP
    return Session("s", ts, np.stack([f[0] for f in frames]), np.stack([f[1] for f in frames]))


def test_counts_correct_wrong_and_repeat() -> None:
    rec = recognizer("Elma", "Kapı", None)
    attempts, extra = score(resting_hands_session(3), ["Elma"] * 3, rec, "hospital", LIVE_CONFIG)
    assert [a.outcome for a in attempts] == ["correct", "wrong", "repeat"]
    assert extra == 0
    table = totals_table([(LIVE_CONFIG, attempts, extra)])
    assert "(live) | 3 | 1 | 1 | 1 | 0 | 0 | 0 |" in table
    assert "Elma" not in table


def test_hold_inside_a_sign_is_a_split_for_one_config_and_whole_for_the_other() -> None:
    # Ortasında ~0.6 s duruş olan tek işaret: iki ayar da aynı denemeyi puanlar.
    session = session_from([0.05] * 20 + [0.0] * 18 + [0.05] * 20 + [0.0] * 60)
    assert len(find_attempts(session)) == 1
    short, _ = score(session, ["Elma"], recognizer("Elma", "Elma"), "hospital", parse_config("1.0/0.5/300"))
    long, _ = score(session, ["Elma"], recognizer("Elma"), "hospital", parse_config("0.8/0.3/700"))
    assert [a.outcome for a in short + long] == ["split", "correct"]


def test_attempt_without_a_clip_is_missed() -> None:
    session = session_from([0.05] * 30 + [0.0] * 90)
    # Eşik hareketin hızının üstünde: klip çıkmaz.
    attempts, _ = score(session, ["Elma"], recognizer(), "hospital", parse_config("5.0/5.0/300"))
    assert attempts[0].outcome == "missed"


def test_count_mismatch_is_refused_and_skip_fixes_it() -> None:
    session = resting_hands_session(3)
    with pytest.raises(ValueError, match="expected 2 attempts, found 3"):
        score(session, ["Elma"] * 2, recognizer(), "hospital", LIVE_CONFIG)
    attempts, extra = score(
        session, ["Kapı"] * 2, recognizer("Kapı", "Kapı"), "hospital", LIVE_CONFIG, skip=[1]
    )
    assert [a.outcome for a in attempts] == ["correct", "correct"]
    assert extra == 1  # atlanan denemenin klibi hiçbir işarete yazılmaz
    with pytest.raises(ValueError, match="no attempt"):
        find_attempts(session, [4])


def test_sign_names_ignore_case_and_must_exist() -> None:
    assert resolve_signs("elma, KAPI,ışık", LABELS) == list(LABELS)
    with pytest.raises(ValueError, match="Su"):
        resolve_signs("Elma,Su", LABELS)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    session = resting_hands_session(3)
    path = tmp_path / "s.npz"
    np.savez(path, ts=session.ts, landmarks=session.landmarks, mask=session.mask)
    scenarios = tmp_path / "scenarios.json"
    scenarios.write_text(json.dumps({"hospital": {"threshold": 0.6, "labels": list(LABELS)}}), encoding="utf-8")
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    monkeypatch.setenv(SCENARIOS_PATH_ENV, str(scenarios))
    return path


def test_cli_compares_configs_and_can_hide_names(saved, capsys) -> None:
    args = [str(saved), "--signs", "elma", "--config", "1.0/0.5/300", "--config", "0.8/0.3/500"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "placeholder model" in out and "1. Elma:" in out
    assert "| 1.0/0.5/300" in out and "| 0.8/0.3/500" in out
    assert main([*args, "--totals-only"]) == 0
    assert not any(label in capsys.readouterr().out for label in LABELS)


def test_cli_lists_attempts_when_the_count_is_wrong(saved, capsys) -> None:
    assert main([str(saved), "--signs", "Elma", "--repeat", "2"]) == 2
    err = capsys.readouterr().err
    assert "expected 2 attempts, found 3" in err and "  3: " in err
    assert main([str(saved), "--signs", "Yok"]) == 2
    with pytest.raises(SystemExit):
        live_eval.main([str(saved), "--signs", "Elma", "--config", "1.0"])
