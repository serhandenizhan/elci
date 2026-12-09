# claude.md

Living project memory for Elci. Update after every completed step.

## Project

Browser-based Turkish Sign Language (TID) communication prototype for hospital and pharmacy scenarios (COE401 / SWE403, Istinye University, two-person team: Serhan and Kemal).

## Current Status

- 2026-12-09: Local Git repository initialized on `main` with initial folder layout, `.gitignore`, `README.md`, and updated `ELCI_PROJECT_CONTEXT.md`.
- No application or ML code written yet. Remote GitHub repository not created yet.

## Completed

- Locked team roles: Person A (Serhan: data, AI, initial repo setup), Person B (Kemal: FastAPI/WebSocket backend, frontend, browser MediaPipe, deployment).
- Verified AUTSL (CodaLab active) and BosphorusSign22k (744 signs, 6 signers, 22,542 videos; EULA via authors).
- Locked MVP landmark contract: MediaPipe Tasks API (HandLandmarker + PoseLandmarker), two hands (42 points) + upper body (11-13 points), shoulder-midpoint origin and shoulder-width scaling.
- Locked initial success thresholds (adjustable) and GitHub PR rules (`main` protected, PR required, no datasets/weights/secrets in repo).
- Created local repository skeleton (`src/`, `web/`, `experiments/`, `tests/`, `notebooks/`, `data/`).

## Decisions

- Target tier date: February 2027 (MVP end of January 2027, final delivery June 2027).
- Frameworks: PyTorch + MediaPipe Tasks API (Python and browser stay on matching versions).
- Language: English for code, identifiers, commits, and docs; Turkish for code comments. No em dashes in `.md` or `.docx` files.

## Next Step

- Create initial commit on `main` after review.
- Create GitHub remote repository, push `main`, and enable `main` branch protection.
- Start Sprint 1 tasks: AUTSL/BosphorusSign22k access + Python landmark extraction pipeline (Person A); browser MediaPipe + FastAPI WebSocket skeleton (Person B).
