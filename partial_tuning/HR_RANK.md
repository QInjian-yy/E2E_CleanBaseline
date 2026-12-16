# HR ranking supervision

G14 uses the G6 LR+4HR configuration and training seed 1. All instances contribute to the slide classifier. The ranking objective compares only HR scores in the shared bag. Each region contributes one LR score followed by four HR scores, so the trainer removes the LR entries before applying the existing HR annotations.

G12 uses training seed 1 and the G8 configuration. G13 uses training seed 2 and the G11 configuration. Both use the Seed123 five-fold partition, BF16, 50 epochs per fold, the shared FastRAM settings, and the official EUPE and ABMILX forward passes. Encoder LR is `5e-6` and MIL LR is `2e-4`.

Train, Val and Test all use the existing four HR crops per region from the same fold-specific LR selector, which was trained separately with XML supervision. This experiment uses each fold's Train XML to label crops already in the fixed bag for ranking. Val and Test use the cached crops and slide labels. A tumor slide with no lesion among its four-crop groups retains its positive slide label and uses slide CE alone.

The labeler intersects the cached Level 0 crop rectangles with CAMELYON16 XML contours. It joins ordered XML vertices into polygons and subtracts exclusion contours from the tumor area. A crop with at least 5% tumor is positive. Zero overlap with both tumor and exclusion contours on a reliably annotated slide is negative. Smaller nonzero tumor overlap and crops overlapping only an exclusion are ignored. Missing or unusable XML and bags without both instance classes use slide CE alone. The labeler joins the cached rectangles in the order used by the image loader. It reads each fold's XML only for positive Train slides.

On a bag with valid pairs, the objective is `CE + 0.1 * mean(softplus(1 - (s_pos - s_neg)))`. The loss uses all within-bag positive/negative pairs. Scores are the FP32 average across the eight heads after Attention Plus and before Softmax, captured from the original ABMILX forward pass. Val AUC selects the best epoch. Test reuses the HR-only evaluator with CE and the existing prediction threshold.

The run records the annotation ZIP hash, each fold's Train XML and target hashes, cache hashes, and counts of bags with usable pairs. The epoch log includes slide CE, unweighted Rank Loss averaged over supervised bags, and the number of bags that contributed Rank Loss.

## G17 种子 2 的 LR + 4HR 排序监督复验

G17 用旧 ResNet18 逐折 Top4 缓存和 G10 的同一配置，在训练 WSI 上加入 G14 的 HR 排序监督。与 G10 比较排序监督的效果，与 G14 比较同一方法在两个训练种子下的表现。五折均训练 50 轮并按最高 Val AUC 选权重。比较使用逐折 Val AUC 和五折均值，外层 Test 依固定协议在选点后报告。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
run="eupe_abmilx_lrhr_rank_enc5e6_fast_g17_seed2_$stamp"
screen -L -Logfile "partial_tuning/runs/${run}.screen.log" -dmS "$run" \
  bash partial_tuning/launch_g17.sh "$stamp"
```

## G15 Region-level cross-attention

G15 tests whether giving ABMILX a low-resolution feature informed by local high-resolution evidence improves slide classification. It uses G14 as the paired control. It adds one eight-head cross-attention layer before ABMILX. Each region's LR embedding is the query and the four HR embeddings from that same region are the keys and values. The layer adds its output back to the LR embedding. ABMILX receives the enriched LR embedding followed by the original four HR embeddings, with an input shape of `[1, 5N, 768]` for a slide with `N` regions. The output projection starts at zero to match G14 at initialization. The cross-attention parameters use the MIL learning rate.

The fixed ResNet18 Top4 cache, Seed123 folds, seed 1, 50 epochs per fold, FastRAM and the training-fold-only HR ranking loss match G14. Validation AUC selects each fold's checkpoint. Compare paired outer-fold AUC, tumor sensitivity and specificity with G14.

[DSMIL (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Dual-Stream_Multiple_Instance_Learning_Network_for_Whole_Slide_Image_Classification_CVPR_2021_paper.pdf) pairs lower-magnification context with its higher-magnification children. [HAG-MIL (IJCAI 2023)](https://www.ijcai.org/proceedings/2023/176) uses lower-magnification attention to guide inspection of finer tissue. [ZoomMIL (ECCV 2022)](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/8070_ECCV_2022_paper.php) learns multilevel zooming and aggregates evidence across magnifications. G15 borrows the regional correspondence and learns how to fuse the already cached HR crops.

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
run="eupe_abmilx_lrhr_rank_crossattn_g15_seed1_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir -p partial_tuning/runs
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data/cleanbaseline_hr_rank/geometry \
  TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python \
  screen -L -Logfile "partial_tuning/runs/${run}.screen.log" -dmS "$run" \
  bash launch_fast.sh rank "$run" --config partial_tuning/config_lrhr_5e6_cross_attention.yaml \
  --annotations /data/cleanbaseline_hr_rank/lesion_annotations.zip --device cuda:0 --data-root /data/CAMELYON16
```

## Screen queue on GPU-3090

Prepare a CAMELYON16 annotation ZIP with root-level `slide_id.xml` members and Shapely 2.0.7 in the path below. Both are stored under `/data` outside Git.

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
stamp=$(date +%Y%m%d_%H%M%S)
queue="eupe_abmilx_hr_rank_g12_g13_${stamp}"
mkdir -p partial_tuning/runs
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data/cleanbaseline_hr_rank/geometry \
  TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python \
  screen -L -Logfile "partial_tuning/runs/${queue}.screen.log" -dmS "$queue" \
  bash partial_tuning/launch_hr_rank_serial.sh "$stamp" /data/cleanbaseline_hr_rank/lesion_annotations.zip
```

The queue starts G13 only after G12 completes its five Fit folds and Test. The queue holds the project lock across the two groups. Run directories, per-group logs and the Screen log are all under `partial_tuning/runs/`.

[Ranking-Aware Multiple Instance Learning](https://medinform.jmir.org/2026/1/e84417/)
