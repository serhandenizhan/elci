"""Kaydedilmiş canlı oturumu eğitilmiş modelle puanlar (Sprint 2, B3).

Kullanıcı bilinen işaretleri belli bir sırayla yapar; oturum
session_recorder.py ile kaydedilir. Bu araç aynı kaydı bir ya da birkaç
segmenter ayarıyla oynatır ve her deneme için sonucu sayar. Böylece ayarlar
aynı hareketler üzerinde karşılaştırılır.

    ELCI_MODEL_PATH=/yol/best.pt ELCI_SCENARIOS_PATH=/yol/scenarios.json \\
        python -m src.api.live_eval data/sessions/<dosya>.npz \\
        --signs "A,B,C" --repeat 3 --config 1.0/0.5/300 --config 0.8/0.3/500

Denemeler modelden bağımsız bulunur: aralarında ATTEMPT_GAP_MS'ten uzun
duruş olan hareketler ayrı denemedir. Sayı beklenenle tutmazsa araç puan
vermez, bulduğu denemeleri listeler; fazlalık (ör. eli kaldırma) --skip ile
çıkarılır. Tahmine bakarak eşleştirme yapılmaz, çünkü sonucu iyi gösterirdi.

Çıktı işaret adlarını içerir; gerçek listeyle alınan ayrıntılı çıktı repoya
konmaz. --totals-only yalnızca toplamları yazar.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from src.api.inference import (
    ModelLoadError,
    Prediction,
    Recognizer,
    ScenarioConfigError,
    default_recognizer,
    model_path_from_env,
    scenarios_for_model,
    scenarios_path_from_env,
    Scenario,
)
from src.api.segment_replay import Session, load_session
from src.api.segmenter import LIVE_CONFIG, Clip, SegmenterConfig, SignSegmenter

ATTEMPT_GAP_MS = 1000
# Denemeleri bulan geniş ayar: işaret içindeki kısa duruşlar bölmez, üst sınır yoktur.
ATTEMPT_CONFIG = SegmenterConfig(
    min_hand_speed=0.8,
    keep_hand_speed=0.3,
    end_gap_ms=ATTEMPT_GAP_MS,
    max_duration_ms=600_000,
    max_frames=100_000,
)
# missed: klip yok; split: tek işaretten birden çok klip çıktı.
OUTCOMES = ("correct", "wrong", "repeat", "missed", "split")


@dataclass(frozen=True)
class Attempt:
    sign: str
    outcome: str
    predictions: tuple[Prediction, ...]


def cut(session: Session, config: SegmenterConfig) -> list[Clip]:
    seg = SignSegmenter(config)
    events = []
    for ts, lm, mk in zip(session.ts, session.landmarks, session.mask):
        events.extend(seg.push(int(ts), lm, mk))
    events.extend(seg.flush())
    return [e.clip for e in events if e.kind == "end" and e.clip is not None]


def find_attempts(session: Session, skip: Sequence[int] = ()) -> list[tuple[int, int]]:
    """Denemelerin (başlangıç, bitiş) ts aralıkları; skip 1'den başlayan numaralardır."""
    spans = [(c.ts_start, c.ts_end) for c in cut(session, ATTEMPT_CONFIG)]
    bad = [n for n in skip if not 1 <= n <= len(spans)]
    if bad:
        raise ValueError(f"--skip: no attempt {bad}; found {len(spans)}")
    return [s for i, s in enumerate(spans, 1) if i not in set(skip)]


def _owner(clip: Clip, spans: Sequence[tuple[int, int]]) -> int | None:
    """Klibin en çok örtüştüğü deneme; hiçbiriyle örtüşmüyorsa None."""
    overlaps = [min(clip.ts_end, e) - max(clip.ts_start, s) for s, e in spans]
    best = max(range(len(spans)), key=overlaps.__getitem__)
    return best if overlaps[best] > 0 else None


def score(
    session: Session,
    signs: Sequence[str],
    recognizer: Recognizer,
    scenario: str,
    config: SegmenterConfig,
    skip: Sequence[int] = (),
) -> tuple[list[Attempt], int]:
    """(denemeler, hiçbir denemeye ait olmayan klip sayısı)."""
    spans = find_attempts(session, skip)
    if len(spans) != len(signs):
        raise ValueError(f"expected {len(signs)} attempts, found {len(spans)}")
    owned: list[list[Prediction]] = [[] for _ in spans]
    extra = 0
    for clip in cut(session, config):
        i = _owner(clip, spans)
        if i is None:
            extra += 1
            continue
        owned[i].append(recognizer.predict(clip.landmarks, clip.mask, scenario))
    attempts = []
    for sign, preds in zip(signs, owned):
        if not preds:
            outcome = "missed"
        elif len(preds) > 1:
            outcome = "split"
        elif preds[0].label is None:
            outcome = "repeat"
        else:
            outcome = "correct" if preds[0].label == sign else "wrong"
        attempts.append(Attempt(sign, outcome, tuple(preds)))
    return attempts, extra


def resolve_signs(names: str, labels: Sequence[str]) -> list[str]:
    """Virgülle ayrılmış adları senaryodaki yazımla eşler (harf boyutu önemsiz)."""
    signs = []
    for name in (n.strip() for n in names.split(",")):
        found = scenarios_for_model([Scenario("x", (name,), 0.5)], labels) if name else ()
        if not found:
            raise ValueError(f"unknown sign in this scenario: {name!r}")
        signs.append(found[0].labels[0])
    return signs


def parse_config(text: str) -> SegmenterConfig:
    """'min/keep/gap' -> LIVE_CONFIG'in bu üç değeri değiştirilmiş hali."""
    try:
        speed, keep, gap = text.split("/")
        return replace(
            LIVE_CONFIG,
            min_hand_speed=float(speed),
            keep_hand_speed=float(keep),
            end_gap_ms=int(gap),
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"need min/keep/gap, e.g. 1.0/0.5/300: {exc}") from exc


def describe(cfg: SegmenterConfig) -> str:
    text = f"{cfg.min_hand_speed}/{cfg.keep_hand_speed}/{cfg.end_gap_ms}"
    return f"{text} (live)" if cfg == LIVE_CONFIG else text


def totals_table(results: Sequence[tuple[SegmenterConfig, list[Attempt], int]]) -> str:
    lines = [
        "| Config | Attempts | " + " | ".join(o.capitalize() for o in OUTCOMES) + " | Extra clips |",
        "|" + "---|" * (len(OUTCOMES) + 3),
    ]
    for cfg, attempts, extra in results:
        counts = [sum(a.outcome == o for a in attempts) for o in OUTCOMES]
        lines.append(f"| {describe(cfg)} | {len(attempts)} | {' | '.join(map(str, counts))} | {extra} |")
    return "\n".join(lines)


def detail_lines(attempts: Sequence[Attempt]) -> list[str]:
    lines = []
    for i, a in enumerate(attempts, 1):
        shown = ", ".join(f"{p.top_k[0][0]} {p.confidence:.2f}" for p in a.predictions) or "-"
        lines.append(f"{i:3}. {a.sign}: {a.outcome} ({shown})")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("session", type=Path)
    parser.add_argument("--signs", required=True, help="sign names in the order performed, comma separated")
    parser.add_argument("--repeat", type=int, default=3, help="times each sign was made in a row")
    parser.add_argument("--scenario", default="hospital")
    parser.add_argument("--config", type=parse_config, action="append", metavar="MIN/KEEP/GAP")
    parser.add_argument("--skip", type=int, nargs="+", default=[], metavar="N", help="attempts to ignore")
    parser.add_argument("--totals-only", action="store_true", help="print no sign names")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")

    try:
        model_path = model_path_from_env()
        recognizer = default_recognizer(model_path, scenarios_path_from_env())
        if args.scenario not in recognizer.scenarios:
            raise ValueError(f"unknown scenario {args.scenario!r}; use one of {recognizer.scenario_names()}")
        names = resolve_signs(args.signs, recognizer.scenarios[args.scenario].labels)
        signs = [s for s in names for _ in range(args.repeat)]
        session = load_session(args.session)
        spans = find_attempts(session, args.skip)
        if len(spans) != len(signs):
            print(f"error: expected {len(signs)} attempts, found {len(spans)}:", file=sys.stderr)
            t0 = int(session.ts[0]) if len(session.ts) else 0
            for i, (start, end) in enumerate(find_attempts(session), 1):
                note = " (skipped)" if i in args.skip else ""
                print(f"  {i}: {(start - t0) / 1000:.1f} s to {(end - t0) / 1000:.1f} s{note}", file=sys.stderr)
            return 2
        results = []
        for cfg in args.config or [LIVE_CONFIG]:
            attempts, extra = score(session, signs, recognizer, args.scenario, cfg, args.skip)
            results.append((cfg, attempts, extra))
    except (ModelLoadError, ScenarioConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if model_path is None:
        print("WARNING: placeholder model, these counts mean nothing")
    print(totals_table(results))
    if not args.totals_only:
        for cfg, attempts, _ in results:
            print(f"\n{describe(cfg)}")
            print("\n".join(detail_lines(attempts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
