# claude.md

Living project memory for Elci. Update after every completed step.

## Project

Browser-based Turkish Sign Language (TID) communication prototype for hospital and pharmacy scenarios (COE401 / SWE403, Istinye University, two-person team: Serhan and Kemal).

## Current Status

- 2026-12-09: PR #1 (`feat/landmark-extraction`) merged into `main`.
- 2026-12-09: `feat/live-landmark-stream` (Person B, Sprint 1): browser camera to MediaPipe to WebSocket to FastAPI pipeline works end to end. 91/91 pytest and 13/13 Node tests passing. Verified with a real webcam. PR open for Person A review.
- 2026-12-09: `feat/sign-prediction-pipeline` (Person B, stacked on `feat/live-landmark-stream`): server-side sign segmentation, proposed model interface, scenario filter and confidence threshold with a dummy model. 133/133 pytest passing. Model interface awaits Person A's agreement.
- 2026-12-09: `feat/prediction-ui` (Person B, stacked on `feat/sign-prediction-pipeline`): prediction UI with scenario picker, recording indicator, result card, "Could you repeat?" state, history and scenario vocabulary. 133/133 pytest and 21/21 Node tests passing. Verified with a real webcam.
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
- WebSocket now sends `segment` (start/discard) and `prediction` messages, accepts `{"type": "set_scenario"}`, and `GET /scenarios` lists scenarios. Measured in the browser: sign end to prediction about 320 ms with the dummy model (300 ms of it is the end-of-sign wait).
- Implemented prediction UI (`web/index.html`, `web/js/prediction-view.js`, `web/js/main.js`): scenario picker filled from `GET /scenarios` (now also returns each scenario's labels) and sent with `set_scenario` on change and on every reconnect; recording badge and red frame while a sign is being recorded; result card with the recognized sign, calibrated confidence bar and top-3, or "Tekrar eder misiniz?" with the closest guess when below the threshold; last 8 recognized signs; scenario vocabulary; sign end to result latency in the technical panel. Placeholder labels now use proper Turkish spelling.
- Ported the landmark contract and normalization to JS (`web/js/landmarks.js`); `tests/js/landmarks.test.mjs` matches the Python fixture exactly on all 6 cases.

## Decisions

- Target tier date: February 2027 (MVP end of January 2027, final delivery June 2027).
- Frameworks: PyTorch + MediaPipe Tasks API (Python and browser stay on matching versions).
- Language: English for code, identifiers, commits, and docs; Turkish for code comments. No em dashes in `.md` or `.docx` files.
- Sprint 1 web page uses plain HTML + ES modules (no build step), served by FastAPI. The long-term frontend framework is still open.
- Proposed model contract (pending Person A): input normalized `(T, 55, 3)` float32 landmarks and `(T, 55)` bool mask for one sign clip, variable `T`; output `(C,)` calibrated (temperature-scaled) logits in `labels` order. The API applies the scenario filter, softmax and threshold. Confidence thresholds must be tuned per scenario on validation data.
- Browser models: `hand_landmarker` (float16) and `pose_landmarker_lite` (float16) from Google's model bucket. Offline extraction should use the same model variants (to confirm with Person A).

## Next Step

- Person A reviews the `feat/live-landmark-stream` PR and the model interface in `src/api/inference.py`.
- Person B: tune segmentation (`end_gap_ms`, `max_wrist_y`) with real signing on a webcam; record real fps and latency numbers under `experiments/`.
- Shared: replace placeholder scenario lists with 30-50 AUTSL signs per scenario once label files are available.
- Confirm pose model variant (lite vs. full) shared by offline and browser extraction.
- Measure real fps and end-to-end latency on a real webcam (not measurable in a headless preview).
- Obtain AUTSL CodaLab keys and BosphorusSign22k EULA access; test extractor on real sample videos.
- Browser normalization parity against `tests/fixtures/landmark_sample.json` is done (`tests/js/`); next is a real-video cross-check once AUTSL samples are available.
