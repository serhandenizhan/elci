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
- Checked on the same clips: left and right hands match the pose wrists (median distance 0.10 against 0.84 to 0.88 for the opposite wrist), and neither mirroring, swapping the hands, dropping z nor resampling in time improves the other 9 signs (Top-1). This suggested that a left/right or mirroring problem was unlikely; the second model showed otherwise for one sign (see below).
- Several signs were given the same wrong label nearly every time. A likely cause is that the dictionary form differs from the form in the training data, but this is not verified. Compare the forms with the dataset videos before drawing conclusions about the model.

## Second model on the same recordings (2026-12-27)

A new hospital checkpoint (Transformer, 50 classes shown as 44 words because some words have two sign variants) was scored on the 2026-12-26 recordings. The signer did not sign again, so this compares the two models on identical movements, not a new live test. Setting 0.8/0.3/500, now the live one, threshold 0.6.

| Model | Attempts | Correct | Wrong | Repeat | Missed | Split | Extra clips |
|---|---|---|---|---|---|---|---|
| BiLSTM, 44 classes | 87 | 30 | 23 | 14 | 1 | 19 | 3 |
| Transformer, 50 classes | 87 | 28 | 20 | 19 | 1 | 19 | 3 |

Without the most repeated sign the new model is correct on 4 of 50 attempts (first model: 6 of 50).

Threshold, counted per clip. "Random movements" are clips from 7 older recordings of movements that are not signs, so every name shown there is wrong.

| Model | Threshold | Correct | Wrong | Repeat | Random movements given a name |
|---|---|---|---|---|---|
| BiLSTM | 0.60 | 37 | 40 | 33 | 28 of 87 |
| BiLSTM | 0.85 | 31 | 17 | 62 | 19 of 87 |
| BiLSTM | 0.95 | 19 | 12 | 79 | 6 of 87 |
| Transformer | 0.60 | 37 | 35 | 38 | 54 of 87 |
| Transformer | 0.85 | 28 | 13 | 69 | 21 of 87 |
| Transformer | 0.95 | 22 | 2 | 86 | 7 of 87 |

Findings:
- On these recordings the new model is not clearly better. It gives a name to random movements about twice as often at threshold 0.6.
- A higher threshold removes wrong answers but turns most signs into "repeat". The threshold is still 0.6: these numbers come from one signer and were not checked on separate recordings, so they do not justify a new value.
- The way a sign is made decides the result: one word was performed in three ways with clearly different hand positions. The new model recognized it 3 of 3 times in one way (confidence 0.96 or higher) and 0 of 6 times in the other two. This supports the explanation that the signed form differs from the form in the training data, but it is one word and one signer.
- Mirroring matters for some signs: when the same clips were mirrored before prediction, one word went from 0 of 8 to 6 of 8 clips with the right top guess, while the most repeated sign fell from 33 to 27 of 47 and another word from 3 to 0 of 9. This fits the finding in PR #25 that the dataset videos are very likely mirrored. It does not explain the other failing signs: five words stayed at 0 clips with and without mirroring.
- Neither model has a "not a sign" class, so it must choose one of the known words for any movement.

## Live attempts with the mirror-augmented model (2026-12-27)

Checkpoint: Transformer, 50 classes, trained with `--live-augment --mirror-augment` (PR #25). Live setting 0.8/0.3/500, threshold 0.6, one signer. This time the signer copied stick-figure examples of the dataset forms instead of a dictionary. Attempts were assigned to signs from the performed order, the pauses and the similarity of the hand paths to the examples, not from the model output.

| Movement | Attempts | Correct | Wrong | Repeat | Split |
|---|---|---|---|---|---|
| Sign 1 | 4 | 0 | 2 | 1 | 1 |
| Sign 2 | 3 | 3 | 0 | 0 | 0 |
| Sign 3 | 8 | 1 | 1 | 3 | 3 |
| Not a sign | 7 | - | 5 | 0 | 2 |

- None of the clips from the split sign attempts showed the right word.
- All 7 random movements, including the 2 split ones, were given a name; one of them also produced a repeat prompt.
- The repeat prompt appeared in 6 of the 15 sign attempts (7 times). The signer found its message clear.
- Copying the dataset form was enough for one sign, not for the other two. The cause is not known.
- On the recordings of 2026-12-26 this model is correct on 26 of 87 attempts and names 37 of 87 random clips.

Attempts come from motion, so one long or interrupted sign can count as two attempts, and moving the hands into place can count as one. Commit only totals here: the detailed output of `live_eval` contains sign names from the class list, which is kept out of this repository.
