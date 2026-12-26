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

## Results (2026-12-26, first live test)

MacBook Air M2 webcam, Chrome, one signer who looked the signs up in an online TID dictionary. Trained BiLSTM (44 labels), hospital scenario, threshold 0.6. 10 signs in two sessions, 87 attempts. One sign was repeated much more often (37 attempts, partly for the latency run), so it is also listed separately. The signer named each movement group from a replay of the landmarks without seeing the model output. Sign names are not stored here.

| Config | Attempts | Correct | Wrong | Repeat | Missed | Split | Extra clips |
|---|---|---|---|---|---|---|---|
| 1.0/0.5/300 (live) | 87 | 24 | 12 | 9 | 11 | 31 | 3 |
| 0.8/0.3/500 (PR #19) | 87 | 30 | 23 | 14 | 1 | 19 | 3 |

| Config | Correct, most repeated sign | Correct, other 9 signs |
|---|---|---|
| 1.0/0.5/300 (live) | 19 of 37 | 5 of 50 |
| 0.8/0.3/500 (PR #19) | 24 of 37 | 6 of 50 |

Findings:
- Segmentation: exactly one clip per attempt rises from 45 of 87 (52%) to 67 of 87 (77%), split attempts fall from 31 to 19 and missed ones from 11 to 1. This agrees with the check on dataset clips in PR #19. The model was trained on clips cut with the first setting.
- Still hand with 0.8/0.3/500: no clip during 18 s of an uninterrupted still hold in the recording. Clips appeared only when the hand was raised or lowered.
- Recognition is far below the offline test (Top-1 0.96 for this model on its held-out signer). With the second setting only 4 of the 10 signs were recognized at least once; for 6 signs the right label was never the top guess.
- Checked on the same clips: left and right hands match the pose wrists (median distance 0.10 against 0.84 to 0.88 for the opposite wrist), and neither mirroring, swapping the hands, dropping z nor resampling in time improves the other 9 signs (Top-1). A left/right or mirroring bug is therefore unlikely.
- Several signs were given the same wrong label nearly every time. A likely cause is that the dictionary form differs from the form in the training data, but this is not verified. Compare the forms with the dataset videos before drawing conclusions about the model.

Attempts come from motion, so one long or interrupted sign can count as two attempts, and moving the hands into place can count as one. Commit only totals here: the detailed output of `live_eval` contains sign names from the class list, which is kept out of this repository.
