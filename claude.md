# claude.md

Living project memory for Elci. Update after every completed step.

## Project

Browser-based Turkish Sign Language (TID) communication prototype for hospital and pharmacy scenarios (COE401 / SWE403, Istinye University, two-person team: Serhan and Kemal).

## Current Status

- 2026-12-09: `feat/landmark-extraction` branch ready for commit and PR (70/70 pytest passing, code review clean).
- GitHub remote live at `https://github.com/serhandenizhan/elci` with protected `main` branch.

## Completed

- Locked team roles: Person A (Serhan: data, AI, initial repo setup), Person B (Kemal: FastAPI/WebSocket backend, frontend, browser MediaPipe, deployment).
- Verified AUTSL (CodaLab active) and BosphorusSign22k (744 signs, 6 signers, 22,542 videos; EULA via authors).
- Implemented MVP landmark schema, isotropic normalization (`aspect_ratio = H/W`, unmirrored canonical orientation, 55 points), and signer-independent splits under `src/preprocessing/`.
- Implemented offline MediaPipe Tasks API (`HandLandmarker` + `PoseLandmarker`) extractor under `src/extraction/mediapipe_extractor.py`.
- Added shared cross-platform fixture (`tests/fixtures/landmark_sample.json`, 6 cases including 16:9) and 70 unit tests (`tests/test_preprocessing.py`, all passing).

## Decisions

- Target tier date: February 2027 (MVP end of January 2027, final delivery June 2027).
- Frameworks: PyTorch + MediaPipe Tasks API (Python and browser stay on matching versions).
- Language: English for code, identifiers, commits, and docs; Turkish for code comments. No em dashes in `.md` or `.docx` files.

## Next Step

- Commit `feat/landmark-extraction`, push branch, and open PR into `main`.
- Obtain AUTSL CodaLab keys and BosphorusSign22k EULA access; test extractor on real sample videos.
- Sync with Person B (Kemal) on browser MediaPipe parity against `tests/fixtures/landmark_sample.json`.
