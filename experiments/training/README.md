# Training results: hospital scenario, 44 labels

Runs of 2026-12-26, made with `notebooks/bosphorus_pilot_training.ipynb` on a Colab GPU runtime.
Only aggregate results are stored here. Sign names, per-class scores, landmarks and model files are not part of the repository.

## Setup

- Data: BosphorusSign22k, hospital scenario, 44 labels, 1714 samples, 6 signers. One signer has only 3 samples and always stays in the training set.
- Splits are signer-independent. The test signer is not used for training, early stopping or calibration.
- Seed 42, up to 80 epochs, patience 15, batch size 32, learning rate 0.001, weight decay 0.01, augmentation on, at most 128 frames per clip.
- Parameters: BiLSTM 720940, Transformer 453036.
- These runs used the live segmenter as of `main` at that time (`pre_roll_ms=300`, `keep_hand_speed=0.5`).

## Fixed split

Train: User_3, User_4, User_5, User_6 (1185 samples). Validation: User_7 (260). Test: User_2 (269).

### Without trimming (`--trim none`)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9423 | 0.9331 | 1.0000 | 0.9375 | 0.0353 | 0.0368 | 1.1321 | 31 | 93.9 |
| Transformer | 0.8962 | 0.9517 | 1.0000 | 0.9530 | 0.0451 | 0.0536 | 1.0724 | 25 | 53.8 |

### Trimmed with the live segmenter rule (`--trim live`)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9038 | 0.9554 | 0.9963 | 0.9475 | 0.0329 | 0.0321 | 1.5672 | 47 | 110.6 |
| Transformer | 0.8423 | 0.8736 | 0.9926 | 0.8619 | 0.0465 | 0.0646 | 1.0882 | 17 | 39.9 |

With `--trim live` the validation and test clips are trimmed too, so the two tables are not measured on identical inputs. The segmenter split 283 of the 1714 clips and found no segment in 87 (those were kept whole).

## Signer rotation (`--trim none`)

Each signer with enough samples is the test signer once. User_3 is in the training set in every fold.

### Test User_2, validation User_4 (1054 / 391 / 269 train / validation / test samples)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9642 | 0.9703 | 1.0000 | 0.9682 | 0.0240 | 0.0236 | 0.9702 | 48 | 123.5 |
| Transformer | 0.9821 | 0.9963 | 1.0000 | 0.9943 | 0.0107 | 0.0092 | 0.9493 | 73 | 104.6 |

### Test User_4, validation User_5 (934 / 389 / 391 train / validation / test samples)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9100 | 0.8977 | 0.9974 | 0.8883 | 0.0228 | 0.0254 | 0.9757 | 22 | 66.2 |
| Transformer | 0.9666 | 0.9514 | 1.0000 | 0.9487 | 0.0221 | 0.0263 | 0.9396 | 53 | 81.2 |

### Test User_5, validation User_6 (923 / 402 / 389 train / validation / test samples)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.8881 | 0.9717 | 0.9974 | 0.9684 | 0.0148 | 0.0554 | 1.5474 | 40 | 99.4 |
| Transformer | 0.8607 | 0.8817 | 0.9974 | 0.8484 | 0.0427 | 0.0424 | 1.2637 | 28 | 49.8 |

### Test User_6, validation User_7 (1052 / 260 / 402 train / validation / test samples)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9500 | 0.8557 | 0.9627 | 0.8597 | 0.1008 | 0.0876 | 1.1916 | 71 | 152.6 |
| Transformer | 0.9423 | 0.8881 | 0.9627 | 0.8859 | 0.0720 | 0.0437 | 1.3397 | 60 | 93.7 |

### Test User_7, validation User_2 (1185 / 269 / 260 train / validation / test samples)

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Macro Top-1 | ECE raw | ECE calibrated | Temperature | Best epoch | Train seconds |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.9963 | 0.9385 | 0.9962 | 0.9290 | 0.0343 | 0.0429 | 0.6059 | 74 | 169.9 |
| Transformer | 1.0000 | 0.9154 | 0.9885 | 0.8892 | 0.0530 | 0.0530 | not fitted | 53 | 94.9 |

### Summary over the 5 folds

| Model | Metric | Mean | Min | Max |
|---|---|---|---|---|
| BiLSTM | Test Top-1 | 0.9268 | 0.8557 | 0.9717 |
| BiLSTM | Test Top-5 | 0.9907 | 0.9627 | 1.0000 |
| BiLSTM | Macro Top-1 | 0.9227 | 0.8597 | 0.9684 |
| BiLSTM | ECE calibrated | 0.0470 | 0.0236 | 0.0876 |
| Transformer | Test Top-1 | 0.9266 | 0.8817 | 0.9963 |
| Transformer | Test Top-5 | 0.9897 | 0.9627 | 1.0000 |
| Transformer | Macro Top-1 | 0.9133 | 0.8484 | 0.9943 |
| Transformer | ECE calibrated | 0.0349 | 0.0092 | 0.0530 |

## Reading these numbers

- Mean Top-1 over the folds is the same for both models within 0.001. These runs do not show that one architecture is better. The Transformer has fewer parameters.
- The result depends strongly on the test signer. Report the mean together with the minimum and maximum.
- The calibrated confidence is not reliably better than the raw one, because each temperature is fitted on a single validation signer. In one fold validation had no errors and no temperature was fitted.
- These are offline results on dataset videos. They do not measure the accuracy of the live application.

## Dataset

Ozdemir, O., Kindiroglu, A. A., Camgoz, N. C., and Akarun, L. BosphorusSign22k Sign Language Recognition Dataset, 2020.
