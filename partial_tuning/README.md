# Partial fine-tuning and LR/HR input comparison

This isolated experiment set leaves the first pure Baseline and `optimized_v1` unchanged. All four runs use the official EUPE ConvNeXt-Tiny and official ABMILX implementations already used by this repository.

## Fixed model and training recipe

- Freeze all EUPE parameters except `downsample_layers.3` and `stages.3`; the official readout LayerNorm is frozen. ABMILX remains trainable.
- Use the original official EUPE feature readout, the original ABMILX head, standard Cross Entropy, AdamW with weight decay `0.01`, BF16, Seed123 folds, seed `1`, original augmentation, and 50 fixed epochs.
- Keep LR `2e-4` for the ABMILX head. Paired encoder LR settings are `2.5e-6` and `1e-5`.
- Each step contains one complete WSI. No custom network layer, projection, pooling, attention, fusion, auxiliary loss, scheduler, or early stopping is introduced.

| Run | WSI input | Encoder LR | Comparison |
| --- | --- | ---: | --- |
| `lr-enc2p5e6` | N LR regions at 512×512 | 2.5e-6 | LR-only partial tuning |
| `lr-enc1e5` | N LR regions at 512×512 | 1e-5 | LR-only, differs only in encoder LR |
| `lrhr-enc2p5e6` | N LR regions plus four HR crops per region | 2.5e-6 | LR+HR partial tuning |
| `lrhr-enc1e5` | N LR regions plus four HR crops per region | 1e-5 | LR+HR, differs only in encoder LR |

The first LR value matches the old ConvNeXt-Tiny best encoder LR ablation. The second was also tested in the previous EUPE+ABMILX partial-tuning run. Those earlier runs additionally changed loss weighting, smoothing, scheduler, and stopping; this set returns to standard CE and fixed 50 epochs so the LR/input comparisons are easier to interpret.

## LR+HR tensor flow

The server has a fold-specific cache with 4 selected 256×256 RGB crops for each of 6,531 LR regions. The cache metadata records `selector_fold` equal to the CV fold, `scale=16`, `k=4`, and `patch_size=256`. Cached crops are keyed by the original HR manifest paths and keep the original selection order. Training applies the same region augmentation parameters to the associated LR image and its four cached crops.

For LR+HR, the shared official EUPE encoder processes the complete LR batch `[N,3,512,512]` and the complete HR batch `[4N,3,256,256]`, yielding `[N,768]` and `[4N,768]`. These features are interleaved by LR region into `[5N,768]`, then passed directly to official ABMILX as `[1,5N,768] → [1,2]`. This is input wiring only; there is no added learnable multi-scale or fusion module. LR-only runs use `[N,3,512,512] → [N,768] → [1,N,768] → [1,2]`.

The HR crops were preselected by existing fold-specific LR selectors. Those selectors are not loaded or included in the new model; the cache index SHA-256 and fold identity are recorded per run. The legacy cache IDs hash the original absolute HR paths, so `hr_source_key_map.json` maps migrated relative region identities to those IDs. Its 6,531 one-to-one entries were checked against all five fold caches. The map SHA-256 is recorded per run, and runtime has no dependency on the old project or old server path. This should be reported as a cached, fold-specific HR selection protocol, not as an end-to-end learned selector.

## Run commands

From the repository root with the `wsi` environment:

```bash
base="eupe_abmilx_partial4_s123_$(date +%Y%m%d_%H%M%S)"
mkdir -p partial_tuning/runs
CUDA_VISIBLE_DEVICES=0 TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python \
  screen -L -Logfile "partial_tuning/runs/${base}.screen.log" -dmS "$base" \
  bash partial_tuning/launch_four_serial.sh "$base" --device cuda:0 --data-root /data/CAMELYON16
```

The launcher completes fit and Test for one five-fold run before starting the next. It writes fold histories, validation-best checkpoints, predictions, metrics, configuration, official model revisions, data hashes, HR cache hashes, and the running code commit under `partial_tuning/runs/<run>/`. Checkpoints remain on the server and are ignored by Git.

Monitor with:

```bash
screen -ls
tail -n 30 -F partial_tuning/runs/eupe_abmilx_partial4_s123_YYYYMMDD_HHMMSS.screen.log
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
free -h
```

## Group 6 on GPU-3090

Group 6 uses the LR+4HR recipe from group 5 with the encoder LR changed from `2.5e-6` to `5e-6` and four CPU augmentation workers. The MIL LR stays at `2e-4`. Run this group separately from the four-run script. The fast launcher runs all five folds for 50 epochs each, then evaluates the best Val AUC checkpoint per fold on Test.

```bash
run="eupe_abmilx_lrhr_enc5e6_fast_g6_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=0 TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python \
  screen -L -Logfile "$PWD/partial_tuning/runs/$run.log" -dmS "$run" \
  bash launch_fast.sh partial "$run" --config partial_tuning/config_lrhr_5e6.yaml \
  --device cuda:0 --data-root /data/CAMELYON16
```

## Group 7 on GPU-3090

Group 7 measures the contribution of LR features to group 4. It uses the same fold-specific LR selector and four ordered HR crops per region. The classifier reads only HR pixels. Each region shares one set of augmentation parameters across its four crops. EUPE encodes `[4N,3,256,256]` and ABMILX receives `[1,4N,768]` once per slide. The manifest and LR path metadata still identify the regions.

Use `config_hr_1e5.yaml` with the fast launcher. The encoder LR is `1e-5`, the MIL LR is `2e-4`, and four CPU workers apply augmentation. Each of the five folds runs for 50 epochs. The Test phase loads the checkpoint with the highest Val AUC per fold and verifies the same HR index hashes. Check `lr_cache_bytes` and `lr_prepare_s` in the logs. Both should be zero.

Run the maximum bag check on the idle GPU before launching a fresh run.

```bash
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
run="eupe_abmilx_hr_enc1e5_fast_g7_$(date +%Y%m%d_%H%M%S)"
"$TRAIN_PYTHON" -B -u -m E2E_CleanBaseline.training_support.verify_fast --device cuda:0 \
  max-bag --input-mode hr --output "partial_tuning/runs/$run-max" &&
  screen -L -Logfile "$PWD/partial_tuning/runs/$run.log" -dmS "$run" \
    bash launch_fast.sh partial "$run" --config partial_tuning/config_hr_1e5.yaml \
    --device cuda:0 --data-root /data/CAMELYON16
```

## Group 8 on GPU-3090

Use `config_hr_5e6.yaml` with the same 4HR-only data and fast launcher as group 7.
The encoder learning rate is `5e-6`. Compare groups 7 and 8 for the encoder
learning rate, and groups 6 and 8 for the LR input with four augmentation
threads and the same learning rates. Fit all five folds for 50 epochs and
select each checkpoint by Val AUC before Test.

## Group 9 on GPU-3090

Use `config_hr_2p5e6.yaml` with the group 8 launcher and a new run name.
The encoder learning rate is `2.5e-6`. Groups 7, 8, and 9 use the same
4HR-only data, four augmentation threads, and five folds of 50 epochs
to compare encoder learning rates by Val AUC.

## Groups 10 and 11 on GPU-3090

Group 10 repeats group 6 with training seed 2. Group 11 repeats group 8
with the same seed. Both use the Seed123 split, Encoder LR `5e-6`,
MIL LR `2e-4`, four augmentation threads and five folds of 50 epochs.
The pair measures whether the effect of adding LR recurs across training seeds.

The launcher runs group 10 Fit and Test, then group 11 Fit and Test.
The project lock covers the queue, and each run has its own log.

```bash
stamp=$(date +%Y%m%d_%H%M%S)
queue="eupe_abmilx_enc5e6_seed2_g10_g11_$stamp"
mkdir -p partial_tuning/runs
CUDA_VISIBLE_DEVICES=0 TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python \
  screen -L -Logfile "$PWD/partial_tuning/runs/$queue.log" -dmS "$queue" \
  bash partial_tuning/launch_seed2_serial.sh "$stamp"
```

## Historical boundary

The original pure Baseline remains the fixed comparison. Its five-fold Test AUC was `0.7060 ± 0.0767`. The partial-tuning runs with balanced weighted/smoothed CE and early stopping had lower Test AUC (`0.6170` and `0.6075`); these four runs do not copy that combined recipe. Results must be selected by Val AUC, with Test used only after each five-fold fit is complete.
