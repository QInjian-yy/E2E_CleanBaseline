# EUPE + ABMILX full-bag run (incomplete)

## Goal and configuration

This run kept the original pure Baseline recipe and changed EUPE region encoding from chunks of four to one full WSI bag. It used LR-only 512×512 images, Seed123 folds, training seed 1, BF16, all EUPE encoder parameters trainable, standard Cross Entropy, encoder LR `1e-5`, and MIL LR `2e-4`. Network structure and official weights were unchanged.

Data flow: `[N,3,512,512] → EUPE [N,768] → [1,N,768] → ABMILX [1,2]`. The model has 28,086,977 total parameters, all trainable. The run used an RTX 3090.

Run code commit: `24c14c3722e653cfce77851be1560cba0d49cc47`.

## Status and validation

The Screen session was interrupted during Fold 3. Folds 0–2 completed 50 epochs each; Fold 3 completed 20/50 epochs; Fold 4 did not start. The process stopped with `KeyboardInterrupt`. The existing trainer does not save optimizer state, so this is not an exact resumable checkpoint. The experiment was not resumed.

| Fold | Epochs completed | Best epoch | Best Val AUC |
| ---: | ---: | ---: | ---: |
| 0 | 50 | 35 | 0.7204 |
| 1 | 50 | 47 | 0.8009 |
| 2 | 50 | 30 | 0.7204 |
| 3 | 20 | 20 | 0.6743 |
| 4 | 0 | — | — |

For folds 0–2, mean best Val AUC was `0.7472`. The same folds in the first pure Baseline had mean best Val AUC `0.7793`. The three-fold comparison was used to decide not to resume; it is not a five-fold result.

## Partial Test evaluation

The user requested Test inference for the completed folds. These are descriptive three-fold results only, not a five-fold estimate. AUC uses continuous tumor probability; ACC, BACC, Sensitivity, Specificity, and F1 use the fixed argmax prediction.

| Metric | Folds 0–2 mean ± sample SD |
| --- | ---: |
| AUC | 0.7290 ± 0.0322 |
| ACC | 0.6695 ± 0.0209 |
| BACC | 0.6300 ± 0.0086 |
| Sensitivity | 0.4167 ± 0.0786 |
| Specificity | 0.8434 ± 0.0878 |
| F1 | 0.5037 ± 0.0330 |

Per-fold results and the partial aggregate are in [`test_summary.json`](test_summary.json) and [`partial_summary.json`](partial_summary.json). Test predictions are retained for folds 0–2. No checkpoint weights are included in this public archive.

## Reproduction records

- `config.yaml`: configuration used by the pure Baseline entrypoint.
- `run.json`: recorded configuration, data hashes, official source revisions, and environment.
- `eupe_abmilx_s123_full_bag_20261210_093957.log`: complete training log through interruption.
- `fold_0`–`fold_3/epochs.jsonl`: validation history available at interruption.
- `test.log`, `test_summary.json`, and `fold_0`–`fold_2/test_predictions.csv`: partial Test evaluation.

The original run command was `python -B -u -m E2E_CleanBaseline.train fit --run eupe_abmilx_s123_full_bag_20261210_093957 --device cuda:0 --data-root /data/CAMELYON16 --config config.yaml`.
