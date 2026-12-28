# Elci

Real-time Turkish Sign Language (TID) recognition and turn-based communication prototype (COE401 / SWE403 graduation capstone project, Istinye University). It is not a replacement for a professional interpreter and has no commercial use. The first scenarios are hospital and pharmacy.

## Status

As of 2026-12-28:

| Area | State |
|---|---|
| Browser landmark extraction, WebSocket stream, live segmentation | Working |
| Isolated sign recognition (BiLSTM and Transformer) | Trained on BosphorusSign22k hospital and pharmacy subsets |
| Scenario mode, confidence threshold, web interface | Working |
| Sentence generation (TR/EN), speech to text, conversation screen, fingerspelling, deployment | Planned, not built |

Trained checkpoints and the real class lists are not part of this repository. A fresh clone runs with a placeholder model.

## Results

All offline figures use signer-independent splits on dataset videos, with the test signer rotated over 5 signers. They do not measure the accuracy of the live application.

| Measurement | Result |
|---|---|
| Hospital, 44 labels, test Top-1, mean of 5 folds (BiLSTM / Transformer) | 92.7% / 92.7% |
| Demo model type (variant-group Transformer, mirror augmentation), mean word accuracy, hospital / pharmacy | 91.2% / 88.6% |
| Camera to screen latency, MacBook camera, 85 clips, BiLSTM, previous end wait (300 ms) | p50 470 ms, p95 528 ms |
| Latency on recorded video, Mac mini, current end wait (500 ms) | p50 557 ms, p95 591 ms |

Live recognition is much weaker than the offline figures and has not been measured properly:

- In an informal check by one person (tries not counted), most of the tried signs were recognized.
- In a counted trial by another signer, 4 of 15 attempts on three signs were correct, and all 7 random movements were given a word.

Details: [experiments/training](experiments/training/README.md), [experiments/live](experiments/live/README.md), [experiments/latency](experiments/latency/README.md), [experiments/segmentation](experiments/segmentation/README.md).

## Known Limitations

- The model has no "not a sign" class, so any movement is mapped to a known word if it passes the confidence threshold.
- A sign performed differently from the form in the training data is often not recognized.
- The BosphorusSign22k videos appear to be horizontally mirrored (inferred from the data, not confirmed by the authors). Mirror augmentation is used to cover both hands.
- The current demo model was trained before a fix that swaps the mouth corner points during mirroring. The effect has not been measured; retraining is pending.
- Two signs separated by a pause of 0.5 s or less can be merged into one clip.
- Live tests so far cover very few signers and do not include a fluent TID user.

## Architecture

Hybrid edge + cloud:
- Browser extracts hand and upper-body pose landmarks with MediaPipe Tasks API (raw video never leaves the device).
- FastAPI + WebSocket backend runs sign recognition (PyTorch BiLSTM / Transformer), scenario filtering and confidence thresholding on temperature-scaled scores. Sentence generation is planned.

## Running Locally

```bash
python -m venv ~/.venvs/elci && source ~/.venvs/elci/bin/activate
pip install -r requirements.txt
uvicorn src.api.app:app --reload --port 8000
```

Open `http://localhost:8000` and press the camera button. The page loads MediaPipe Tasks (`@mediapipe/tasks-vision@1.3.0`) and its models from public CDNs, extracts landmarks in the browser, and streams only coordinates to `ws://localhost:8000/ws/landmarks`. Camera access needs `localhost` or HTTPS.

Pick a scenario (General, Hospital, Pharmacy), start the camera, make a sign, then keep your hands still or lower them for a moment. The server cuts the stream into one-sign clips based on hand movement and returns a prediction per clip; the page shows the recognized sign with its confidence, or asks you to repeat when the model is not confident. By default it uses a placeholder model and placeholder hospital/pharmacy sign lists, so predictions are not meaningful.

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

The model tests need PyTorch (`pip install -r requirements-ml.txt`) and are skipped without it.

CI (`.github/workflows/ci.yml`) runs both suites and a check that no data, weights or secrets are tracked on every pull request.

The JS tests check that the browser normalization in `web/js/landmarks.js` reproduces the Python reference on `tests/fixtures/landmark_sample.json` exactly.

## Training

```bash
pip install -r requirements.txt -r requirements-ml.txt
python -m src.models.run_training --manifest /path/manifest.csv \
    --data-dir /path/landmarks --out-dir /path/runs/exp1 --arch both
```

- The manifest has the columns `video_path,label,signer_id,sample_id`; each sample is read from `<data-dir>/<sample_id>.npz` (output of `src.extraction.batch`).
- Both models use the same signer-independent split and seed. The split is written to `split.json` and can be reused with `--split-file`, or set by hand with `--val-signers` and `--test-signers`.
- The automatic split keeps a signer with less than half the median sample count in the training set.
- Early stopping and temperature calibration use the validation set. The test set is only used for the final Top-1, Top-5 and ECE. Choose the model and the trim setting from the validation Top-1 column, not from the test results.
- If the validation set has no errors the temperature cannot be fitted: it stays 1.0, the table says `not fitted`, and the confidence score must not be treated as calibrated.
- The comparison table only holds runs with the same data, split, segmenter, training and augmentation settings.
- `--trim live` cuts each clip with the live segmenter rule (`LIVE_CONFIG`). The default is `none`.
- `--live-augment` also trains with input that looks like the live camera: the resting hand missing, lower body and elbows outside a narrow frame, and fewer frames. It is off by default.
- `--mirror-augment` also trains with the mirror image of clips (other hand), with probability 0.5. It is off by default. It can raise confusion between signs that differ by hand or direction, so check word pairs.
- Every run also measures the model on held-out clips distorted in the same ways (second table in `comparison.md`). The distortions are simulated on landmarks, so they indicate a direction and are not camera results. The fixed values are in `src/models/distortions.py`.
- Results are in `comparison.md` and in one folder per model (`best.pt`, `summary.json`, `run_config.json`, `test_metrics.json`, `predictions.npz`). Keep the output folder outside the repository.

The server can load `best.pt` with `TorchSignPredictor.from_checkpoint`.

`notebooks/bosphorus_pilot_training.ipynb` runs the pilot training on a free Colab GPU.

## Dataset

Ozdemir, O., Kindiroglu, A. A., Camgoz, N. C., and Akarun, L. BosphorusSign22k Sign Language Recognition Dataset, 2020. Access is granted by the authors; the data is not redistributed here.

## Project Docs

- [ELCI_PROJECT_CONTEXT.md](ELCI_PROJECT_CONTEXT.md): Single source of truth for scope, architecture, data, landmark contract, evaluation thresholds, and team roles.
- [claude.md](claude.md): Living project log updated after every step.

## Working Rules

- Direct push to `main` is forbidden. Work on feature/fix branches (`feat/...`, `fix/...`, `docs/...`) and open a Pull Request.
- Never commit datasets, extracted landmarks, model weights, or secrets.
- Code, file names, commit messages, and documentation are in English; code comments are in Turkish.
