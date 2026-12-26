# Elci

Real-time Turkish Sign Language (TID) recognition and turn-based communication prototype (COE401 / SWE403 graduation capstone project, Istinye University).

## Architecture

Hybrid edge + cloud:
- Browser extracts hand and upper-body pose landmarks with MediaPipe Tasks API (raw video never leaves the device).
- FastAPI + WebSocket backend runs sign recognition (PyTorch LSTM / Transformer), scenario filtering, calibrated confidence thresholding, and sentence generation.

## Running Locally

```bash
python -m venv ~/.venvs/elci && source ~/.venvs/elci/bin/activate
pip install -r requirements.txt
uvicorn src.api.app:app --reload --port 8000
```

Open `http://localhost:8000` and press the camera button. The page loads MediaPipe Tasks (`@mediapipe/tasks-vision@1.3.0`) and its models from public CDNs, extracts landmarks in the browser, and streams only coordinates to `ws://localhost:8000/ws/landmarks`. Camera access needs `localhost` or HTTPS.

Pick a scenario (General, Hospital, Pharmacy), start the camera, raise your hands to sign and lower them when the sign is done. The server cuts the stream into one-sign clips and returns a prediction per clip; the page shows the recognized sign with its confidence, or asks you to repeat when the model is not confident. By default it uses a placeholder model and placeholder hospital/pharmacy sign lists, so predictions are not meaningful.

To run a trained model, install PyTorch and point `ELCI_MODEL_PATH` at a checkpoint written by `src/models/trainer.py` (`best.pt`):

```bash
pip install -r requirements-ml.txt
ELCI_MODEL_PATH=/path/to/best.pt uvicorn src.api.app:app --port 8000
```

If the file is missing or cannot be loaded the server stops with an error; it never falls back to the placeholder model. Keep checkpoints outside the repo.

Scenarios live in `config/scenarios.json`, which holds placeholder lists. The real class lists are not committed to this public repo: keep them in a file outside it and set `ELCI_SCENARIOS_PATH` to that file. Labels are the Turkish display names the model was trained on, and `threshold` is the confidence below which the page asks the user to repeat:

```json
{"hospital": {"threshold": 0.6, "labels": ["doktor", "hastane"]}, "pharmacy": {"threshold": 0.6, "labels": ["ilaç"]}}
```

```bash
ELCI_SCENARIOS_PATH=/path/to/scenarios.json uvicorn src.api.app:app --port 8000
```

Restart the server after editing the file. With a trained model, labels are matched to the model ignoring letter case (Turkish dotted and dotless i included). Labels the loaded model does not know are skipped with a warning in the log, and a scenario left without labels is hidden.

Tests:

```bash
pytest -q
node --test tests/js/*.test.mjs
```

CI (`.github/workflows/ci.yml`) runs both suites and a check that no data, weights or secrets are tracked on every pull request.

The JS tests check that the browser normalization in `web/js/landmarks.js` reproduces the Python reference on `tests/fixtures/landmark_sample.json` exactly.

## Project Docs

- [ELCI_PROJECT_CONTEXT.md](ELCI_PROJECT_CONTEXT.md): Single source of truth for scope, architecture, data, landmark contract, evaluation thresholds, and team roles.
- [claude.md](claude.md): Living project log updated after every step.

## Working Rules

- Direct push to `main` is forbidden. Work on feature/fix branches (`feat/...`, `fix/...`, `docs/...`) and open a Pull Request.
- Never commit datasets, extracted landmarks, model weights, or secrets.
- Code, file names, commit messages, and documentation are in English; code comments are in Turkish.
