# Elçi: Project Context

Real-time Turkish Sign Language recognition and two-way communication.

This file is the single source of context for everyone (people and AI agents) working on Elçi. Read it fully before starting any task. If a decision here changes, update this file in the same commit.

Last updated: 2026-12-09
Status: Proposal approved for the pre-assessment stage. Roles, MVP landmark contract, initial success thresholds, and GitHub PR rules locked. Repository setup next.

---

## 1. What Elçi is

Elçi is a web-based prototype that enables short, turn-based conversations between a Turkish Sign Language (Türk İşaret Dili, TİD) user and a person who does not know TİD.

- **Sign to text/speech:** The camera captures the signer. Hand, body and face landmarks are extracted in the browser with MediaPipe. A deep learning model recognizes signs from these landmarks. The recognized sign sequence is turned into a natural Turkish or English sentence by an LLM and can optionally be read aloud (TTS).
- **Speech to text:** The hearing person speaks. Speech is transcribed to text (Whisper) and shown to the signer.

The first target scenarios are **hospital** and **pharmacy** conversations.

Elçi is a graduation capstone project (COE401 / SWE403, İstinye University, Software Engineering), built by a two-person team. It is not a replacement for a professional interpreter.

## 2. Problem

Most hearing people do not know TİD, so deaf and hard-of-hearing people struggle with short, everyday interactions, especially in high-stakes places like hospitals and pharmacies. Existing tools mostly recognize isolated signs and output word lists, not readable sentences. TİD word order is different from Turkish word order, so a raw list of recognized signs is not a usable sentence.

There is no external stakeholder or partner organization. The project follows the hypothetical-problem track and uses open datasets.

## 3. Research question

When building sentences from recognized sign sequences, does a prompt-based LLM produce more accurate and meaning-preserving Turkish/English sentences than a simple rule-based baseline?

There are two comparison axes in the project:

1. **Recognition model:** LSTM vs. a lightweight Transformer.
2. **Sentence generation:** rule-based baseline vs. LLM.

## 4. Scope

### In scope (tiered)

| Tier | Content | Target date |
|---|---|---|
| MVP | Isolated sign recognition on landmarks, LSTM vs. Transformer comparison, scenario mode, confidence score, basic web UI | End of January 2027 |
| Target | LLM sentence generation (TR + EN) vs. rule-based baseline, speech-to-text (Whisper), conversation screen, fingerspelling, cloud deployment | February 2027 |
| Bonus | Learning mode, LoRA fine-tuning of the LLM, continuous recognition | Only if time allows |

Final delivery: June 2027 (graduation).

### Features

| Feature | Description | Tier |
|---|---|---|
| Scenario mode | User picks a scenario (Hospital / Pharmacy). The model is trained on all classes, but at inference it only predicts among the 30-50 signs relevant to that scenario. This raises live accuracy without shrinking the training set. The real class lists are kept outside the public repo and passed with `ELCI_SCENARIOS_PATH`. | MVP |
| Confidence score | If the model is not confident, the app asks "Could you repeat?" instead of showing or speaking a wrong translation. Scores are calibrated before thresholding. | MVP |
| Conversation screen | Two-sided chat view, like subtitles: sign to text/speech on one side, speech to text on the other. | Target |
| Fingerspelling | Letter-by-letter recognition of the TİD manual alphabet for names, places and words outside the vocabulary. Letters are static hand shapes, so this is easier than word recognition. | Target (optional in the proposal) |
| Learning mode | A hearing user sees a sign, performs it to the camera, and the system scores it. Reuses the recognition model. Needs a database. | Bonus |

### Out of scope

- Continuous, free-form sign language translation (only as bonus research).
- Text-to-sign generation with an avatar.
- Replacing a professional interpreter.
- Any commercial use (dataset license forbids it, see section 6).

## 5. Architecture

Hybrid edge + cloud. Decided.

```
Browser (client)
  Camera -> MediaPipe (landmark extraction, runs on device)
         -> landmark coordinates only (no video leaves the device)
         -> WebSocket / HTTP
Backend (FastAPI, cloud)
  Sign classifier (LSTM or Transformer)
  Scenario filter + calibrated confidence threshold
  Sentence generation (rule-based baseline | LLM), TR or EN
  Speech-to-text (Whisper)
  Optional TTS
         -> text / audio back to browser
```

Why this design:

- Real-time performance even on weak devices, since only small coordinate arrays are sent.
- Privacy: in a hospital scenario the person's video never leaves their device.
- The team already knows FastAPI.

Deployment: free tier cloud, Hugging Face Spaces or Render (not decided yet). A database is only needed for the learning mode bonus.

## 6. Data

### Primary: BosphorusSign22k (decided 2026-12-25)

- 744 signs (428 health, 163 finance, 174 daily; some belong to more than one group), 22,542 videos, 6 signers. Health signs are recorded by only 5 of them.
- License: non-commercial scientific research only. The corpus must not be redistributed, and small portions of it must not be used in publications. Publications must cite the dataset.
- Access: granted on 2026-12-16 after a supervisor-signed EULA was sent to the authors.
- Use: scenario classes for Hospital and Pharmacy. Because there are few signers, report this as a limitation and keep the split signer-independent.
- Orientation (found 2026-12-27): the videos are very likely horizontally mirrored, so one-handed signs appear left-handed although the live camera path gives the unmirrored view. This is inferred from hand usage across all five health signers and from sample frames, and is not confirmed by the authors. See the mirror augmentation in section 7.

### Optional: AUTSL

- 226 isolated signs, about 36,302 videos, 43 signers.
- License: academic and research use only. Commercial use forbidden. Code can be open source, but the dataset and models trained on it cannot be distributed commercially.
- Access: files are encrypted and decryption keys could not be obtained (the CodaLab competition is closed). Add it later only if access is granted.

### Reference

- The official Güncel Türk İşaret Dili Sözlüğü (Ministry of Family and Social Services) has about 2,000 words and 11,428 videos. Useful for vocabulary reference, not as a training set.

### Rules when combining datasets

- Build an explicit label mapping between datasets. The same word can have different labels or dialect variants.
- Normalize landmarks (center on body, scale by shoulder width) to reduce domain shift between datasets.
- Balance classes.
- Use a **signer-independent** test split: no signer appears in both train and test. Otherwise accuracy numbers are inflated.

## 7. Models and methods

### Landmark extraction and contract (MVP)

- **API:** MediaPipe Tasks API (`HandLandmarker` + `PoseLandmarker`) on both Python (offline) and browser JS (live). Both sides stay on matching/compatible versions and upgrade together when newer versions release.
- **MVP keypoint subset:** two hands (21 + 21 = 42 points) + upper body pose (13 key joints: nose, ears, mouth corners, shoulders, elbows, wrists, hips; 55 points total). Face landmarks are deferred to a later sprint to keep MVP simple and fast.
- **Canonical orientation and aspect ratio:** unmirrored view (`left_shoulder.x > right_shoulder.x`; browser passes raw frames to MediaPipe and mirrors only the preview with CSS; MediaPipe Tasks returns anatomical Left/Right labels directly on unmirrored frames, so no label swap is applied). Optional `aspect_ratio` (`H / W`, default `1.0`) scales `y` before normalization so 1:1 AUTSL and 16:9 webcams stay geometrically identical without cropping.
- **Normalization:** scale `y` by `aspect_ratio`, center every frame on the shoulder midpoint `(0, 0)`, and divide `(x, y, z)` by shoulder width so camera distance does not skew predictions.
- **WebSocket payload:** JSON per frame (`{ "ts": <ms>, "pose": [...], "left_hand": [...], "right_hand": [...], "aspect_ratio": <H/W> }`). Raw video never leaves the browser.
- **Consistency rule:** offline extraction (Python) and live extraction (browser, JS) must produce matching normalized arrays on shared test fixtures. Keep the normalization spec in one place and test both sides against the same fixtures.

### Sign recognition

- Compare an LSTM and a lightweight Transformer on landmark sequences.
- Training on GPU: Kaggle Notebooks (main, T4/P100, 12h sessions, weekly quota) and Google Colab free tier (backup). No paid GPU needed because landmark data is small.
- Confidence calibration: temperature scaling, measured with ECE (Expected Calibration Error), before applying the confidence threshold.
- Training entry point: `python -m src.models.run_training`. Both architectures share one signer-independent split and seed. A signer with less than half the median sample count stays in the training set.
- Cutting training clips with the live segmenter rule is optional (`--trim live`, default off). Which setting to use is open until both are measured on real data.
- Demo model (decided 2026-12-27): Transformer on variant groups (forms of a word are separate classes, shown as one word), trained with `--trim live --live-augment --mirror-augment`.
- Mirror augmentation (`--mirror-augment`, training only, default off) flips `x` and swaps left and right points with probability 0.5, so both hands work despite the mirrored dataset. The landmark contract and the live path are unchanged. Cost: some word pairs that differ by direction or hand are confused more often. Camera evidence: one person, about 3 uncounted tries per sign form; five forms were recognised with either hand, while the model without mirroring missed the two forms tried with the right hand. Note: the current demo model and mirror results were produced before the `mouth_left`/`mouth_right` swap fix in `mirror_clip`; its effect has not been measured.

### Sentence generation

- **Baseline:** rule-based reordering and templates from TİD gloss sequence to Turkish/English.
- **Main:** prompt-based open LLM (free, open-weight model preferred over paid APIs). Exact model not chosen yet.
- LoRA fine-tuning is a bonus only.

### Speech

- Speech-to-text: Whisper (open model).
- TTS: optional, for reading generated sentences aloud.

## 8. Evaluation and initial success thresholds

Initial targets (adjustable based on real experimental results):

| What | Metric | Initial target | Tier |
|---|---|---|---|
| Sign recognition (Top-1) | Signer-independent accuracy | >= 70% (226 classes), >= 80% (scenario mode) | MVP |
| Sign recognition (Top-5) | Signer-independent Top-5 accuracy | >= 90% | MVP |
| Calibration | ECE after temperature scaling | <= 0.08 | MVP |
| System latency | End-to-end (camera to result on screen) | <= 1.0 s (MVP), <= 2.5 s with LLM (Target) | MVP / Target |
| Sentence generation | BLEU, chrF | LLM beats rule-based baseline by >= +5 chrF | Target |
| Human evaluation | Meaning preservation (1-5 scale) | >= 3 raters x 50 sentences, mean >= 4.0 / 5.0 | Target |

Every experiment must be reproducible: fixed seeds, saved configs, results logged next to the config that produced them.

## 9. Tech stack

| Layer | Choice | Status |
|---|---|---|
| Landmarks | MediaPipe Tasks API (HandLandmarker + PoseLandmarker, Python + JS) | Decided |
| Models | Python, PyTorch | Decided |
| Training | Kaggle, Colab | Decided |
| Backend | FastAPI, WebSocket for live stream | Decided |
| LLM | Open-weight model | Model not chosen |
| STT | Whisper | Decided |
| Frontend | Web app | Framework not chosen |
| Deployment | Hugging Face Spaces or Render | Not chosen |
| Database | Only for learning mode | Bonus |

## 10. Suggested repository layout

```
elci/
  claude.md              # living project memory, updated at every step
  ELCI_PROJECT_CONTEXT.md
  data/                  # gitignored; raw videos and extracted landmarks
  notebooks/             # exploration only, no production logic
  src/
    extraction/          # offline MediaPipe landmark extraction
    preprocessing/       # normalization (shared logic), splits, label mapping
    models/              # LSTM, Transformer, training, calibration
    sentence/            # rule-based baseline and LLM generation
    speech/              # Whisper STT, optional TTS
    api/                 # FastAPI app, WebSocket endpoints
  web/                   # frontend, browser MediaPipe, UI
  experiments/           # configs and result logs
  tests/
```

## 11. Roadmap

Team capacity: about 6-8 hours per person per week, alongside other courses and work. Plan accordingly; do not schedule more than this.

**Semester 1 (until end of January 2027)**
1. BosphorusSign22k access (done).
2. Offline landmark extraction for the BosphorusSign22k videos.
3. Normalization, label mapping, signer-independent splits.
4. Train and compare LSTM vs. Transformer. Calibrate confidence.
5. First prototype: browser landmarks to FastAPI to prediction, with scenario mode.

**Semester 2 (February to June 2027)**
1. Rule-based sentence baseline, then LLM sentence generation (TR + EN). Compare.
2. Whisper speech-to-text.
3. Conversation screen, fingerspelling.
4. Cloud deployment.
5. Live tests, human evaluation, final report.
6. Bonus items only after all of the above work.

## 12. Risks

| Risk | Mitigation |
|---|---|
| Only 6 signers (5 for health) in BosphorusSign22k | Signer-independent splits, augmentation, report the limitation; consider other open TİD datasets. |
| Missing words in scenario vocabulary | Fingerspelling for missing words. |
| Train/serve skew between Python and browser landmarks | Same MediaPipe version, shared normalization spec, cross-checked fixtures. |
| Inflated accuracy from signer overlap | Signer-independent splits only. |
| Live accuracy much lower than test accuracy (lighting, camera, new signers) | Scenario mode, calibrated confidence threshold, "repeat" prompt. |
| Free tier limits (Kaggle quota, Colab disconnects, cloud cold starts) | Kaggle as main, Colab as backup; small models; cache extracted landmarks. |
| LLM hallucinating content not in the signs | Constrained prompts, keep gloss sequence visible, human evaluation of meaning preservation. |
| Scope creep | Bonus tier stays bonus. Continuous recognition is not attempted before Target is done. |

## 13. Open decisions

- Frontend framework (owned by Person B).
- Exact open-weight LLM (must run on free infrastructure).
- Deployment target (Hugging Face Spaces vs. Render).
- Exact 30-50 signs per scenario (Hospital / Pharmacy), once dataset label files are available.

## 14. Working standards and GitHub rules (mandatory)

- **claude.md:** keep a `claude.md` in the repo root and update it at every step (what was done, decisions, current state, next step).
- **Protected main branch:** direct push to `main` is forbidden. Every task happens on a dedicated branch (`feat/...`, `fix/...`, `docs/...`) and merges only via Pull Request.
- **Mandatory PR review:** every PR (from both Person A and Person B) must pass automated tests and a full review (code quality, tests, security, data/weight/secret leak check, Python vs. browser landmark consistency) before merging.
- **Language:** all code, file names, identifiers, commit messages, and technical documentation in English. Code comments in Turkish.
- **Docs style:** plain, direct engineering language. No emojis, no marketing tone, no em dashes in `.md` or `.docx` files.
- **Prefer free and open tools** over paid APIs.
- **Data and secrets:** never commit datasets, extracted landmarks, model weights trained on licensed datasets, or secrets/API keys. Respect the academic-only license.

## 15. Team roles and ownership

| Role | Owner | Scope |
|---|---|---|
| Person A: Data and AI | Serhan | Initial Git/GitHub repo skeleton, dataset access (AUTSL, BosphorusSign22k), offline MediaPipe landmark extraction (`src/extraction`), normalization and splits (`src/preprocessing`), LSTM/Transformer training and calibration (`src/models`, `experiments/`), sentence generation (`src/sentence`) |
| Person B: App and Live Stream | Kemal | FastAPI and WebSocket backend (`src/api`), web UI and browser MediaPipe (`web/`), scenario mode UI, conversation screen, Whisper STT and optional TTS (`src/speech`), cloud deployment and live latency tests |
| Shared | Serhan & Kemal | Python vs. browser landmark contract and fixture tests, 30-50 sign scenario lists, live tests, human evaluation, graduation report |
