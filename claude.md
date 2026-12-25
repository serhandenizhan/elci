# claude.md

Living project memory for Elci. Update after every completed step.

## Project

Browser-based Turkish Sign Language (TID) communication prototype for hospital and pharmacy scenarios (COE401 / SWE403, Istinye University, two-person team: Serhan and Kemal).

## Current Status

- 2026-12-09: PR #1 (`feat/landmark-extraction`) merged into `main`.
- 2026-12-09: Person B's live landmark stream, sign prediction pipeline and prediction UI merged into `main` (PR #2 and PR #5, with Person A's review fixes: segmenter `max_frames`, input validation, reconnect timer, confidence bar clamp). 139/139 pytest and 21/21 Node tests passing.
- 2026-12-10: Person B reviewed Person A's open PRs #6 (batch extraction), #7 (model skeleton) and #8 (hand label swap removal). Suggested merge order: #8, #6, #7.
- 2026-12-10: `fix/pin-models-and-socket-status` (Person B): MediaPipe model files pinned to version 1 with SHA-256 checks in the browser; server status now shows "Bağlı değil" after stopping the camera. 139/139 pytest and 26/26 Node tests passing.
- 2026-12-10: `feat/latency-measurement` (Person B, stacked on `fix/pin-models-and-socket-status`): measurement mode in the web page records fps, MediaPipe time, capture lag, round trip and camera-to-screen latency per sign, then downloads a JSON report. Protocol in `experiments/latency/README.md`. First trial run: about 26.5 fps, natural sign end camera to screen 394 to 543 ms (under the 1.0 s target); 7 of 11 clips hit the 4 s cap. Fixed a segmenter bug found by the run: a long frame gap while recording now ends the clip (`frame_gap`) instead of merging frames across the gap. The summary reports `natural` (hands_down) latency separately. 143/143 pytest and 36/36 Node tests passing.
- 2026-12-11: `feat/segmentation-tuning` (Person B, stacked on `feat/latency-measurement`): motion-based segmentation with hysteresis (`LIVE_CONFIG`: `min_hand_speed=1.0`, `keep_hand_speed=0.5`) chosen from recorded sessions; opt-in local session recording (`ELCI_RECORD_DIR`) and replay tool (`python -m src.api.segment_replay`). With hands kept in view: 13/13 signs and no clip cut at the 4 s cap (old rule: 20 of 22 cut). 167/167 pytest passing.
- 2026-12-26: review fix on `feat/latency-measurement`: the target share shown in the UI (`natural.within_target`) now counts only natural sign ends; forced cuts no longer raise it. 144 pytest and 37 Node tests passing.
- 2026-12-26: review fix on `feat/segmentation-tuning`: a failed session save no longer leaves a `.tmp` file, and `OSError` from the save is logged instead of escaping the WebSocket handler. 241 pytest and 37 Node tests passing.
- 2026-12-26: `feat/load-trained-model` (Person B, Sprint 2 task B1): `ELCI_MODEL_PATH` makes the server load a trained checkpoint. Checked end to end with an untrained synthetic checkpoint only; no real model has been run yet. 255 pytest and 37 Node tests passing.
- 2026-12-26: `feat/scenario-config` (Person B, Sprint 2 task B2, stacked on `feat/load-trained-model`): scenario lists come from `config/scenarios.json`; the page notice follows the loaded model. Checked in the browser with the placeholder model and with an untrained synthetic checkpoint. 279 pytest and 38 Node tests passing.
- GitHub remote live at `https://github.com/serhandenizhan/elci` with protected `main` branch.

## Completed

- Locked team roles: Person A (Serhan: data, AI, initial repo setup), Person B (Kemal: FastAPI/WebSocket backend, frontend, browser MediaPipe, deployment).
- Verified AUTSL (CodaLab active) and BosphorusSign22k (744 signs, 6 signers, 22,542 videos; EULA via authors).
- Implemented MVP landmark schema, isotropic normalization (`aspect_ratio = H/W`, unmirrored canonical orientation, 55 points), and signer-independent splits under `src/preprocessing/`.
- Implemented offline MediaPipe Tasks API (`HandLandmarker` + `PoseLandmarker`) extractor under `src/extraction/mediapipe_extractor.py`.
- Added shared cross-platform fixture (`tests/fixtures/landmark_sample.json`, 6 cases including 16:9) and 70 unit tests (`tests/test_preprocessing.py`, all passing).
- Implemented FastAPI app (`src/api/app.py`): `GET /health`, `WS /ws/landmarks` (validates and normalizes each frame with `src/preprocessing`, replies with an ack carrying the client `ts`, detected groups, `valid` flag, server time, bad frames get an error message without closing the socket), and serves `web/` as static files.
- Implemented browser page (`web/`): MediaPipe Tasks JS 1.3.0 (`HandLandmarker` + `PoseLandmarker`, VIDEO mode, GPU with CPU fallback), raw frames to MediaPipe with CSS-mirrored preview, direct anatomical hand labels (no swap), `aspect_ratio = H / W`, backpressure (max 4 frames in flight), live stats (fps, inference ms, round trip ms).
- Added CI (`.github/workflows/ci.yml`): Python tests, JS parity tests, and a check that no data, weights or secrets are tracked, on every PR.
- Implemented sign segmentation (`src/api/segmenter.py`): per-connection state machine cuts the live stream into one-sign clips (start after 2 active frames, end after 300 ms without hands or at 4 s, clips under 250 ms dropped; optional `max_wrist_y` to ignore resting hands). Active frame = valid frame with at least one hand.
- Implemented recognition layer (`src/api/inference.py`): `SignPredictor` protocol (proposed contract for Person A's model), `Recognizer` with scenario filter (softmax over the scenario's classes only) and per-scenario confidence threshold (below it the result is `repeat`), top-3 candidates. `DummyPredictor` and placeholder hospital/pharmacy lists stand in until AUTSL labels and a trained model exist.
- Trained model loading (`src/api/inference.py`): with `ELCI_MODEL_PATH` set, the server loads that checkpoint through `TorchSignPredictor.from_checkpoint` and names it in the first log line. A missing or unreadable file, or missing PyTorch, stops the server with a `ModelLoadError`; it never falls back to `DummyPredictor`. Without the variable nothing changes and PyTorch is not imported.
- Scenario config (`config/scenarios.json`, read by `load_scenarios` in `src/api/inference.py`): `{name: {"threshold", "labels"}}`, labels are Turkish display names. A malformed file stops the server. Labels unknown to a trained model are skipped with a warning and an empty scenario is hidden; `Recognizer` itself still rejects unknown labels. The placeholder model takes its classes from this file. `GET /scenarios` also returns `placeholder_model`, which selects the notice at the top of the page. The lists are still placeholders.
- WebSocket now sends `segment` (start/discard) and `prediction` messages, accepts `{"type": "set_scenario"}`, and `GET /scenarios` lists scenarios. Measured in the browser: sign end to prediction about 320 ms with the dummy model (300 ms of it is the end-of-sign wait).
- Implemented prediction UI (`web/index.html`, `web/js/prediction-view.js`, `web/js/main.js`): scenario picker filled from `GET /scenarios` (now also returns each scenario's labels) and sent with `set_scenario` on change and on every reconnect; recording badge and red frame while a sign is being recorded; result card with the recognized sign, calibrated confidence bar and top-3, or "Tekrar eder misiniz?" with the closest guess when below the threshold; last 8 recognized signs; scenario vocabulary; sign end to result latency in the technical panel. Placeholder labels now use proper Turkish spelling.
- Live segmentation uses hand motion, not just visibility (`src/api/segmenter.py` `LIVE_CONFIG`): a sign starts when a hand moves faster than 1.0 shoulder widths/s and continues while above 0.5 (hysteresis), ending 300 ms after motion stops. Tuned with `src/api/session_recorder.py` (opt-in, local, `data/sessions`, never committed or deployed) and `src/api/segment_replay.py`; details in `experiments/segmentation/README.md`.
- Implemented measurement mode (`web/js/metrics.js`, Teknik bilgiler > Ölçümü başlat): per-frame inference time, capture lag (`requestVideoFrameCallback` `captureTime`), round trip, and per-sign `result_ms` (sign end to result painted) and `total_ms` (camera to screen); summary with p50/p95 and share under the 1.0 s MVP target. Stores timings only, never images or landmarks. Shows the MediaPipe delegate (GPU/CPU) in use.
- Ported the landmark contract and normalization to JS (`web/js/landmarks.js`); `tests/js/landmarks.test.mjs` matches the Python fixture exactly on all 6 cases.

## Decisions

- Target tier date: February 2027 (MVP end of January 2027, final delivery June 2027).
- Frameworks: PyTorch + MediaPipe Tasks API (Python and browser stay on matching versions).
- Language: English for code, identifiers, commits, and docs; Turkish for code comments. No em dashes in `.md` or `.docx` files.
- Sprint 1 web page uses plain HTML + ES modules (no build step), served by FastAPI. The long-term frontend framework is still open.
- Proposed model contract (pending Person A): input normalized `(T, 55, 3)` float32 landmarks and `(T, 55)` bool mask for one sign clip, variable `T`; output `(C,)` calibrated (temperature-scaled) logits in `labels` order. The API applies the scenario filter, softmax and threshold. Confidence thresholds must be tuned per scenario on validation data.
- Browser models: `hand_landmarker` (float16) and `pose_landmarker_lite` (float16), pinned to version 1 of Google's model bucket (never `/latest/`). URLs and SHA-256 values live in `web/js/models.js`; the browser refuses a file with a different hash. Offline extraction uses the same files (PR #6 records their SHA-256 in `summary.json`): hand `fbc2a300...`, pose lite `59929e1d...`. Changing a model is done on both sides together.

## Next Step

- Person A: address review notes on PRs #6, #7, #8 (update the context file in #8, train/serve clip trimming, CI job with CPU torch) and merge in order #8, #6, #7.
- Person B (Sprint 2, due 2026-12-29): B3 live test with the real model, B4 segmenter pre-roll, B5 latency protocol. Put the real scenario lists in `config/scenarios.json` once Person A confirms they may be committed.
- Person B: run the full 30-sign latency protocol with `LIVE_CONFIG` and commit the results under `experiments/latency/results/`; repeat the segmentation check with Person A and real TID signs.
- Shared: replace placeholder scenario lists with 30-50 AUTSL signs per scenario once label files are available.
- Obtain AUTSL CodaLab keys and BosphorusSign22k EULA access; test extractor on real sample videos.
- Browser normalization parity against `tests/fixtures/landmark_sample.json` is done (`tests/js/`); next is a real-video cross-check once AUTSL samples are available.
