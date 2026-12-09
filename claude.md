# claude.md

Living project memory for Elci. Update after every completed step.

## Project

Browser-based Turkish Sign Language (TID) communication prototype for hospital and pharmacy scenarios (COE401 / SWE403, Istinye University, two-person team: Serhan and Kemal).

## Current Status

- 2026-12-09: PR #1 (`feat/landmark-extraction`) merged into `main`.
- 2026-12-09: `feat/live-landmark-stream` (Person B, Sprint 1): browser camera to MediaPipe to WebSocket to FastAPI pipeline works end to end. 91/91 pytest and 13/13 Node tests passing. Verified with a real webcam. PR open for Person A review.
- GitHub remote live at `https://github.com/serhandenizhan/elci` with protected `main` branch.

## Completed

- Locked team roles: Person A (Serhan: data, AI, initial repo setup), Person B (Kemal: FastAPI/WebSocket backend, frontend, browser MediaPipe, deployment).
- Verified AUTSL (CodaLab active) and BosphorusSign22k (744 signs, 6 signers, 22,542 videos; EULA via authors).
- Implemented MVP landmark schema, isotropic normalization (`aspect_ratio = H/W`, unmirrored canonical orientation, 55 points), and signer-independent splits under `src/preprocessing/`.
- Implemented offline MediaPipe Tasks API (`HandLandmarker` + `PoseLandmarker`) extractor under `src/extraction/mediapipe_extractor.py`.
- Added shared cross-platform fixture (`tests/fixtures/landmark_sample.json`, 6 cases including 16:9) and 70 unit tests (`tests/test_preprocessing.py`, all passing).
- Implemented FastAPI app (`src/api/app.py`): `GET /health`, `WS /ws/landmarks` (validates and normalizes each frame with `src/preprocessing`, replies with an ack carrying the client `ts`, detected groups, `valid` flag, server time, and `prediction: null` until a model exists; bad frames get an error message without closing the socket), and serves `web/` as static files.
- Implemented browser page (`web/`): MediaPipe Tasks JS 1.3.0 (`HandLandmarker` + `PoseLandmarker`, VIDEO mode, GPU with CPU fallback), raw frames to MediaPipe with CSS-mirrored preview, anatomical hand label swap, `aspect_ratio = H / W`, backpressure (max 4 frames in flight), live stats (fps, inference ms, round trip ms).
- Ported the landmark contract and normalization to JS (`web/js/landmarks.js`); `tests/js/landmarks.test.mjs` matches the Python fixture exactly on all 6 cases.

## Decisions

- Target tier date: February 2027 (MVP end of January 2027, final delivery June 2027).
- Frameworks: PyTorch + MediaPipe Tasks API (Python and browser stay on matching versions).
- Language: English for code, identifiers, commits, and docs; Turkish for code comments. No em dashes in `.md` or `.docx` files.
- Sprint 1 web page uses plain HTML + ES modules (no build step), served by FastAPI. The long-term frontend framework is still open.
- Browser models: `hand_landmarker` (float16) and `pose_landmarker_lite` (float16) from Google's model bucket. Offline extraction should use the same model variants (to confirm with Person A).

## Next Step

- Person A reviews the `feat/live-landmark-stream` PR.
- Confirm pose model variant (lite vs. full) shared by offline and browser extraction.
- Measure real fps and end-to-end latency on a real webcam (not measurable in a headless preview).
- Obtain AUTSL CodaLab keys and BosphorusSign22k EULA access; test extractor on real sample videos.
- Browser normalization parity against `tests/fixtures/landmark_sample.json` is done (`tests/js/`); next is a real-video cross-check once AUTSL samples are available.
