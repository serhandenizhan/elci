# Live latency and frame rate measurements

Owner: Person B (Kemal). MVP success criterion from `ELCI_PROJECT_CONTEXT.md`: end-to-end latency (camera to result on screen) of at most 1.0 s.

## What is measured

The web page has a measurement mode (Teknik bilgiler > Ölçümü başlat). It records timings only. No video, image, landmark coordinates or sign names are stored. `meta.placeholder_model` says whether the placeholder model was running, `meta.end_gap_ms` is the end-of-sign wait of the server.

| Field | Meaning |
|---|---|
| `fps` | Frames processed by MediaPipe per second, from frame timestamps |
| `inference_ms` | HandLandmarker + PoseLandmarker time for one frame |
| `capture_lag_ms` | Camera capture to payload ready (includes MediaPipe). Taken from `requestVideoFrameCallback` `captureTime`; `null` where the browser does not report it |
| `rtt_ms` | Frame sent to server acknowledgement (round trip) |
| `result_ms` | Last active frame of a sign (`clip.ts_end`) to result on screen. Includes the segmenter's end-of-sign wait (`end_gap_ms`, see `meta.end_gap_ms`) |
| `total_ms` | `capture_lag_ms` of the sign's last frame + `result_ms`: camera to screen. This is the number compared with the 1.0 s target |
| `server_ms`, `model_ms` | Server-side handling and model time for the clip |
| `within_target` | Share of signs with `total_ms` (or `result_ms` when unknown) at most 1000 ms, over all clips including forced cuts |
| `end_reasons` | How each clip ended: `hands_down` (natural end), `max_duration` (4 s cap), `max_frames`, `frame_gap` (no frames for longer than `end_gap_ms`), `flush` |
| `natural` | `result_ms`, `total_ms` and `within_target` for `hands_down` clips only. **This is the latency to report** |

Each value is summarized as `n`, `mean`, `p50`, `p95`, `min`, `max`. Report p50 and p95, not only the mean.

Only `hands_down` clips include the end-of-sign wait. A clip cut at the 4 s cap ends while the hands are still up, so its `result_ms` is much lower and pulls the overall p50 down. Always report `natural`, and report how many clips were cut by force.

`result_ms` is measured on the next animation frame after the result is written to the page. The end-of-sign wait is a design choice, not processing time: lowering `end_gap_ms` lowers latency but can split one sign into two.

## Protocol

1. Start the server: `uvicorn src.api.app:app --port 8000`, open `http://localhost:8000` in Chrome (desktop) with the tab in front. Background tabs are throttled and give wrong numbers.
2. Start the camera and wait until the frame rate is stable (about 5 s).
3. Press "Ölçümü başlat".
4. Perform at least 30 signs, with hands down between signs (a pause of about 1 s). Vary speed and both hands.
5. Press "Ölçümü bitir ve indir". The JSON file is downloaded.
6. Repeat for each setup below.

Setups to report (at least):

| Setup | Why |
|---|---|
| Laptop, Chrome, GPU delegate, server on localhost | Best case, MVP baseline |
| Same laptop, CPU delegate (GPU unavailable) | Fallback path |
| Deployed server (Hugging Face Spaces) over the internet | Real network round trip |
| Lower-end device if available | Minimum hardware check |

Run it with the trained model (`ELCI_MODEL_PATH`, `ELCI_SCENARIOS_PATH`). A run with the placeholder model must be reported as such, since `model_ms` differs.

## Storing results

- Rename the file to `YYYYMMDD-<device>-<delegate>-<server>.json`, for example `20261210-macbookair-m2-gpu-local.json`, and put it in `experiments/latency/results/`.
- These files hold timings, the browser user agent, CPU core count and model hashes. They hold no personal data, no landmarks and, from `schema_version` 2, no sign names, so they can be committed. Never commit a `schema_version` 1 file recorded with the real model: it contains sign names from the licensed class list.
- Add one row per run to the table below.

| Date | Device | Delegate | Server | fps | inference p50 | natural total p50 / p95 | within 1.0 s | Signs (natural / forced) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-26 | MacBook Air M2, Chrome 159 | GPU | localhost, trained model (BiLSTM, 44 labels) | 27.9 while the tab was visible | 30.6 ms | 470 / 528 ms | 100% | 85 / 0 |

## Findings so far

- 2026-12-10, first trial run (MacBook, Chrome, GPU, 1280x720, local server, dummy model, 11 signs; not stored, below the 30-sign protocol): about 26.5 fps, MediaPipe p50 34 ms / p95 51 ms (the per-frame bottleneck), server about 2 ms. Natural ends: camera to screen 394 to 543 ms (4 signs), all under 1.0 s. 7 of 11 clips hit the 4 s cap because the hands stayed in view, so segmentation needs tuning (`max_wrist_y`, or a motion-based rule). One 5.4 s frame gap was merged into a clip; fixed by ending clips on a `frame_gap`.
- 2026-12-26, first full run with the trained model (B5; 408 s, `end_gap_ms` 300): 85 clips, all natural ends, camera to screen p50 470 ms, p95 528 ms, max 541 ms, all under 1.0 s. About 300 ms of this is the end-of-sign wait; the model itself takes 5.8 ms (p50). The report's own `fps` of 19.4 includes 17 pauses (124 s in total) in which the browser delivered no frames; without gaps longer than 0.5 s it is 27.9. Some clips are parts of one sign, so 85 clips are not 85 signs. One device and one signer on a local server: CPU delegate, a deployed server and `end_gap_ms` 500 (PR #19) are not measured.
