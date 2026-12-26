# Live test with the trained model (Sprint 2, B3)

Owner: Person B (Kemal). Question: how often is a known sign recognized correctly in the live application, and does the segmenter setting change that?

## Protocol

1. Start the server with the trained model and session recording on. The recording holds normalized landmarks only and stays in `data/` (gitignored):
   `ELCI_MODEL_PATH=/path/best.pt ELCI_SCENARIOS_PATH=/path/scenarios.json ELCI_RECORD_DIR=data/sessions uvicorn src.api.app:app --port 8000`
2. Open the page in Chrome, choose the scenario, start the camera.
3. Make each sign 3 times in a row, in a fixed order. Lower or rest the hands for about 2 s after every sign.
4. Press "Durdur". One camera start is one file.
5. Score the file with one or more segmenter settings (`min_hand_speed/keep_hand_speed/end_gap_ms`):

```
ELCI_MODEL_PATH=/path/best.pt ELCI_SCENARIOS_PATH=/path/scenarios.json \
  python -m src.api.live_eval data/sessions/<file>.npz --signs "A,B,C" --repeat 3 \
  --config 1.0/0.5/300 --config 0.8/0.3/500
```

## How attempts are counted

- Attempts are found from motion alone: movements separated by a pause of more than 1 s are separate attempts. The model output is never used to match attempts to signs.
- If the number of attempts does not match, nothing is scored and the attempts are listed with their times. Leave out an extra movement (such as raising the hands) with `--skip N`, or record again.
- Outcomes: `correct`; `wrong` (another sign shown); `repeat` (below the threshold, the page asks to repeat); `missed` (no clip); `split` (more than one clip from one sign). `Extra clips` belong to no attempt.

## Limits

- Every setting is scored on the same movements, but a model trained on clips cut with one setting is at a disadvantage with another. Compare again after retraining.
- One signer and few signs, so these counts do not estimate accuracy for TID users in general.

## Results

Not measured yet. Commit only the totals (`--totals-only`): the detailed output contains sign names from the class list, which is kept out of this repository.
