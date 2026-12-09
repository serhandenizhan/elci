# Elci

Real-time Turkish Sign Language (TID) recognition and turn-based communication prototype (COE401 / SWE403 graduation capstone project, Istinye University).

## Architecture

Hybrid edge + cloud:
- Browser extracts hand and upper-body pose landmarks with MediaPipe Tasks API (raw video never leaves the device).
- FastAPI + WebSocket backend runs sign recognition (PyTorch LSTM / Transformer), scenario filtering, calibrated confidence thresholding, and sentence generation.

## Project Docs

- [ELCI_PROJECT_CONTEXT.md](ELCI_PROJECT_CONTEXT.md): Single source of truth for scope, architecture, data, landmark contract, evaluation thresholds, and team roles.
- [claude.md](claude.md): Living project log updated after every step.

## Working Rules

- Direct push to `main` is forbidden. Work on feature/fix branches (`feat/...`, `fix/...`, `docs/...`) and open a Pull Request.
- Never commit datasets, extracted landmarks, model weights, or secrets.
- Code, file names, commit messages, and documentation are in English; code comments are in Turkish.
