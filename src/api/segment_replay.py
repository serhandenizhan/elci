"""Kaydedilmiş oturumları farklı segmenter ayarlarıyla yeniden oynatır.

Amaç: canlı işaretlemeyle kaydedilmiş oturumlarda (session_recorder.py)
hangi ayarın işaretleri doğru kestiğini ölçmek. Model çalıştırılmaz; yalnızca
SignSegmenter olayları sayılır.

Kullanım (kayıt protokolü experiments/segmentation/README.md içinde):
    python -m src.api.segment_replay a.npz b.npz c.npz --expected 8 6 6
    python -m src.api.segment_replay a.npz --timeline 5

--expected: her oturumda yapılan işaret sayısı (dosya sırasıyla) ya da tek
bir toplam. Verilirse ayarlar hataya göre sıralanır; hata, her oturumda
|klip sayısı - beklenen| değerlerinin toplamıdır (bir oturumdaki fazla klip
diğerindeki eksik klibi gizlemez).
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

import numpy as np

from src.api.segmenter import LIVE_CONFIG, SegmenterConfig, SignSegmenter

# Zorla kesilen klipler: işaret bitmeden sınır yüzünden bitti.
FORCED_REASONS = ("max_duration", "max_frames")


@dataclass(frozen=True)
class Session:
    name: str
    ts: np.ndarray  # (T,) int64
    landmarks: np.ndarray  # (T, 55, 3) float32
    mask: np.ndarray  # (T, 55) bool


@dataclass(frozen=True)
class ClipInfo:
    session: str
    start_s: float  # oturum başından saniye
    end_s: float
    frames: int
    reason: str


def load_session(path: str | Path) -> Session:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        ts = np.asarray(data["ts"], dtype=np.int64)
        lm = np.asarray(data["landmarks"], dtype=np.float32)
        mk = np.asarray(data["mask"], dtype=bool)
    if lm.ndim != 3 or lm.shape[0] != ts.shape[0] or mk.shape != lm.shape[:2]:
        raise ValueError(f"{path}: inconsistent shapes {ts.shape}, {lm.shape}, {mk.shape}")
    return Session(path.stem, ts, lm, mk)


def replay(session: Session, config: SegmenterConfig) -> tuple[list[ClipInfo], int]:
    """Oturumu oynatır; (klipler, atılan kısa klip sayısı) döner."""
    seg = SignSegmenter(config)
    t0 = int(session.ts[0]) if len(session.ts) else 0
    clips: list[ClipInfo] = []
    discards = 0
    events = []
    for ts, lm, mk in zip(session.ts, session.landmarks, session.mask):
        events.extend(seg.push(int(ts), lm, mk))
    events.extend(seg.flush())
    for ev in events:
        if ev.kind == "discard":
            discards += 1
        elif ev.kind == "end" and ev.clip is not None:
            clips.append(
                ClipInfo(
                    session=session.name,
                    start_s=round((ev.clip.ts_start - t0) / 1000, 2),
                    end_s=round((ev.clip.ts_end - t0) / 1000, 2),
                    frames=ev.clip.num_frames,
                    reason=ev.reason or "",
                )
            )
    return clips, discards


def evaluate(
    sessions: Sequence[Session],
    config: SegmenterConfig,
    expected: int | Sequence[int] | None = None,
) -> dict:
    """Bir ayarın tüm oturumlardaki özeti.

    expected: toplam işaret sayısı (int) ya da oturum başına sayılar.
    """
    per_session = expected is not None and not isinstance(expected, int)
    if per_session and len(expected) != len(sessions):
        raise ValueError(f"expected {len(sessions)} counts, got {len(expected)}")
    clips: list[ClipInfo] = []
    counts: list[int] = []
    discards = 0
    for s in sessions:
        c, d = replay(s, config)
        clips.extend(c)
        counts.append(len(c))
        discards += d
    if expected is None:
        error = None
    elif per_session:
        error = sum(abs(n - e) for n, e in zip(counts, expected))
    else:
        error = abs(len(clips) - expected)
    reasons: dict[str, int] = {}
    for c in clips:
        reasons[c.reason] = reasons.get(c.reason, 0) + 1
    durations = [(c.end_s - c.start_s) * 1000 for c in clips]
    forced = sum(reasons.get(r, 0) for r in FORCED_REASONS)
    return {
        "clips": len(clips),
        "discards": discards,
        "forced": forced,
        "reasons": reasons,
        "median_ms": round(median(durations)) if durations else None,
        "max_ms": round(max(durations)) if durations else None,
        "per_session": counts,
        "error": error,
    }


def default_grid() -> list[SegmenterConfig]:
    """Karşılaştırılacak ayarlar. #0 yalnızca görünürlüğe bakan eski kural,
    #1 canlı sunucunun ayarıdır (LIVE_CONFIG)."""
    grid = [SegmenterConfig(), LIVE_CONFIG]
    # max_wrist_y ayrıca denenebilir; laptop kamerasında omuzlar kadrajın
    # altında kaldığı için ilk kayıtlarda etkisi olmadı (bkz. README).
    for speed, keep, gap in itertools.product((0.5, 0.8, 1.0, 1.2), (None, 0.3, 0.4, 0.5), (300, 450, 500)):
        if keep is not None and keep > speed:
            continue
        cfg = SegmenterConfig(min_hand_speed=speed, keep_hand_speed=keep, end_gap_ms=gap)
        if cfg not in grid:
            grid.append(cfg)
    return grid


def _describe(cfg: SegmenterConfig) -> str:
    base = asdict(SegmenterConfig())
    diff = {k: v for k, v in asdict(cfg).items() if v != base[k]}
    text = ", ".join(f"{k}={v}" for k, v in diff.items()) or "visibility only"
    return f"{text} (live)" if cfg == LIVE_CONFIG else text


def rank(results: list[tuple[int, SegmenterConfig, dict]], expected: int | None):
    """Beklenen sayı varsa hataya, sonra zorla kesilene göre sıralar."""
    def key(item):
        _, _, r = item
        return (r["error"] if expected is not None else 0, r["forced"], r["discards"])

    return sorted(results, key=key)


def format_table(results: Iterable[tuple[int, SegmenterConfig, dict]]) -> str:
    lines = [
        "| # | Config | Clips | Per session | Error | Forced | Discards | Median ms | Max ms | End reasons |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, cfg, r in results:
        reasons = ", ".join(f"{k}:{v}" for k, v in sorted(r["reasons"].items()))
        err = "-" if r["error"] is None else r["error"]
        lines.append(
            f"| {idx} | {_describe(cfg)} | {r['clips']} | {'/'.join(map(str, r['per_session']))} | {err} | {r['forced']} | "
            f"{r['discards']} | {r['median_ms']} | {r['max_ms']} | {reasons} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=Path, help="session .npz files")
    parser.add_argument(
        "--expected", type=int, nargs="+", help="signs per session (file order), or one total"
    )
    parser.add_argument("--timeline", type=int, metavar="N", help="list every clip for config #N")
    args = parser.parse_args(argv)

    sessions = [load_session(p) for p in args.sessions]
    expected = None
    if args.expected:
        if len(args.expected) == 1 and len(sessions) > 1:
            expected = args.expected[0]
        elif len(args.expected) == len(sessions):
            expected = args.expected
        else:
            parser.error(f"--expected needs 1 or {len(sessions)} values")
    grid = default_grid()
    if args.timeline is not None:
        cfg = grid[args.timeline]
        print(f"Config #{args.timeline}: {_describe(cfg)}")
        for s in sessions:
            clips, discards = replay(s, cfg)
            print(f"\n{s.name}: {len(clips)} clips, {discards} discarded")
            for c in clips:
                print(f"  {c.start_s:7.2f} s -> {c.end_s:7.2f} s  {c.frames:4d} frames  {c.reason}")
        return 0

    total = sum(len(s.ts) for s in sessions)
    shown = "-" if expected is None else ("/".join(map(str, expected)) if not isinstance(expected, int) else expected)
    print(f"{len(sessions)} session(s), {total} frames, expected signs: {shown}\n")
    results = [(i, cfg, evaluate(sessions, cfg, expected)) for i, cfg in enumerate(grid)]
    print(format_table(rank(results, expected)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
