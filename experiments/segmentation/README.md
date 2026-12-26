# Sign segmentation tuning

Owner: Person B (Kemal). Goal: the live segmenter (`src/api/segmenter.py`) should cut one clip per sign, also when the hands stay in view between signs.

## Problem

The first latency run (`experiments/latency/README.md`) showed 7 of 11 clips cut at the 4 s cap: with the default rule a frame is active whenever a hand is visible, so resting hands in view never end the sign. Capped clips mix a sign with seconds of rest, which the model was not trained on, and the end-of-sign result arrives late.

## Candidate rules

| Option | Rule | Risk |
|---|---|---|
| `max_wrist_y` | A hand only counts when its wrist is above this line (normalized y, shoulder widths below the shoulder midpoint) | Signs at chest or waist level can be missed; depends on camera framing |
| `min_hand_speed` | A hand only counts while its center moves faster than this (shoulder widths per second, averaged over `motion_window_ms` = 200 ms) | Static holds longer than `end_gap_ms` split a sign; the first ~100 ms after a hand appears is not counted |
| `keep_hand_speed` | Hysteresis: once recording, a lower speed keeps the sign going. Signs have fast and slow phases; a single threshold cuts them into fragments | Too low joins back-to-back signs |
| `end_gap_ms` | How long without an active frame before a sign ends | Higher values join signs and add latency; lower values split signs |

## Recording protocol

Recording saves normalized landmarks of the person signing. It is off by default, local only, and the files are never committed (`data/` and `*.npz` are gitignored and the CI hygiene check rejects them). Never enable it on a deployed server.

1. Start the server with recording on:
   `ELCI_RECORD_DIR=data/sessions uvicorn src.api.app:app --port 8000`
   The log says "Session recording is ON".
2. Open `http://localhost:8000` in Chrome, start the camera. Each camera start to "Durdur" becomes one file in `data/sessions/` (a reconnect also starts a new file).
3. Record these sessions and write down how many signs you made in each:
   - **A, resting in view (20 signs):** after each sign, rest the hands in view (on the desk or in front of the chest) for about 2 s. This is the case that fails today.
   - **B, back to back (10 signs):** short pauses (about 0.5 s) with the hands kept up. Checks that signs are not merged.
   - **C, hands down (10 signs):** lower the hands out of view between signs. Checks that the old behavior still works.
4. Compare settings:
   `python -m src.api.segment_replay data/sessions/*.npz --expected 40`
   `--expected` takes one count per file (in order) or a single total. The table is sorted by the summed per-session error, then by clips cut at the cap. Row `#0` is the old visibility-only rule, `#1` (marked "live") is `LIVE_CONFIG`.
5. Check the best candidates clip by clip:
   `python -m src.api.segment_replay data/sessions/<file>.npz --timeline <N>`

Counting tip: the person's own count is often off (in the first sessions a "movement" held several strokes). Use one clear gesture per sign (draw one big circle) with a still pause, and check the count against the speed profile.

## Results (2026-12-11, MacBook webcam, Chrome, GPU, one signer)

Sessions: D = 13 circles with about 3 s still pauses, hands kept in view; E = circles with about 1 s pauses (11 to 13 bursts, some circles had no pause). Earlier sessions A/B/C had loosely counted movements and are used only to check fragmentation.

| Config | D (13) | E | Forced at 4 s cap | Median clip ms | A/B/C discards |
|---|---|---|---|---|---|
| Visibility only (old default) | 14 | 8 | 20 of 22 | 4020 | 1 |
| `min_hand_speed=1.0` | 13 | 11 | 0 | 1025 | 56 |
| **`min_hand_speed=1.0, keep_hand_speed=0.5` (chosen, `LIVE_CONFIG`)** | **13** | **11** | **0** | **1140** | **24** |
| `min_hand_speed=1.0, keep_hand_speed=0.3` | 14 | 11 | 0 | 1200 | 10 |

Findings:
- Resting hands move at about 0.1 to 0.3 shoulder widths per second; signing peaks at 1.5 to 4.5. The gap is wide, so results barely change between 0.5 and 1.2.
- With the laptop webcam the shoulders sit at the bottom edge, so hands are either above the shoulder line or out of view: `max_wrist_y` changed nothing and is left off.
- Hysteresis (`keep_hand_speed=0.5`) halves the short fragments of the single threshold on messy sessions without merging the circles of D.
- `end_gap_ms` stays at 300, so latency does not change. The motion rule notices a sign late, see the pre-roll section below.
- Still-hand check (live webcam, hand held next to the head for 28 s): peak speed 0.05 to 0.22, no clip started. Raising the hand into place is real motion and opens one short clip (about 0.5 s), which is expected; the old rule kept recording for the whole 28 s.
- One signer and one camera only. Repeat with Person A and with real TID signs before the final evaluation.

## Pre-roll (2026-12-26)

The motion rule needs some movement before it fires, so the start of a sign was cut off. `pre_roll_ms` keeps the last idle frames and adds the ones from the `pre_roll_ms` before the first active frame to the clip. All limits (`min_duration_ms`, `max_duration_ms`, `max_frames`) still count from the first active frame, so pre-roll changes where clips start and nothing else. It adds no latency.

Before and after on all 7 recorded sessions (`python -m src.api.segment_replay data/sessions/*.npz`):

| Config | Clips | Per session | Forced at 4 s cap | Discards | Median clip ms |
|---|---|---|---|---|---|
| No pre-roll | 82 | 27/12/16/1/13/11/2 | 3 | 33 | 890 |
| `pre_roll_ms=150` | 82 | 27/12/16/1/13/11/2 | 3 | 33 | 1020 |
| **`pre_roll_ms=300` (chosen, `LIVE_CONFIG`)** | **82** | **27/12/16/1/13/11/2** | **3** | **33** | **1165** |

How much of the start is still missing, on the two clean sessions D and E (24 circles). "Already moved" is the distance between the hand at the first clip frame and its resting position 600 ms before the first active frame, in shoulder widths (23 circles; one had no hand in view at that point).

| `pre_roll_ms` | Already moved, median | Already moved, p90 |
|---|---|---|
| 0 | 0.25 | 0.32 |
| 150 | 0.13 | 0.23 |
| 200 | 0.10 | 0.19 |
| **300 (`LIVE_CONFIG`)** | **0.04** | **0.11** |
| 400 | 0.02 | 0.07 |

- The hand starts moving about 200 to 300 ms (median) before the first active frame, depending on the speed that counts as moving (0.5 or 0.3 shoulder widths per second). This corrects the earlier estimate of 100 to 150 ms in this file.
- 150 ms (the starting value in the sprint plan) recovers about half of the lost start, 300 ms most of it, so `LIVE_CONFIG` uses 300.
- These are circles by one signer, not real TID signs, and the effect on accuracy is not measured. Check it again with the trained model.
- Training clips cut with `LIVE_CONFIG` get the same pre-roll. A model must be trained and served with the same value, so changing it means cutting the training clips again.

## Real TID signs (2026-12-26)

Landmarks of all 1714 hospital clips from BosphorusSign22k (30 fps studio video, one sign per clip, resting hands visible before and after). Settings were ranked on User_2, User_4 and User_6 (1062 clips) and checked on User_5, User_7 and User_3 (652 clips). The movement interval of a clip is the span where a wrist is more than 0.15 shoulder widths from where it rested at the start. "Whole" means exactly one clip that covers at least 90% of that interval. Each clip was followed by about 1.5 s of repeated last frame so the end gap could elapse. All rows use `pre_roll_ms=300`.

Held-out signers (652 clips):

| `min_hand_speed` / `keep_hand_speed` / `end_gap_ms` | Whole | Split | No clip | Result after movement ends, median ms |
|---|---|---|---|---|
| 1.0 / 0.5 / 300 (previous) | 51% | 128 | 34 | 566 |
| 0.8 / 0.3 / 300 | 69% | 112 | 4 | 665 |
| **0.8 / 0.3 / 500 (`LIVE_CONFIG`)** | **86%** | **44** | **2** | **866** |

Costs and limits:
- Two signs separated by a short pause are merged. Synthetic test (movement of clip A, a frozen hold, movement of clip B; 200 pairs): at a 300 ms hold the previous setting merged 57% and this one 96%; at 500 ms 0% and 86%; at 800 ms both 0%.
- The result arrives about 0.3 s later.
- At 15 fps (every second frame) only 69% of clips are whole (previous setting: 37%).
- Clips outside the movement interval: 2 (previous setting: 0). Studio video has no webcam jitter, so false triggers and resting hands still need a check on webcam recordings with this setting. The 2026-12-11 sessions gave one extra clip with `keep_hand_speed=0.3`.
- Training clips are cut with `LIVE_CONFIG`, so a model trained with `--trim live` must be cut and trained again.

