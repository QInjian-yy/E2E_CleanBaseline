# EUPE ConvNeXt HR 取块器

延续 Seed123 和旧 ResNet 取块器的 XML 网格监督。每个外层 fold 只使用该折 Train，按 WSI 分组划出约 20% 的内部验证集。肿瘤区域依靠 XML 多边形减去排除区域，缺少有效 XML 的阳性 WSI 跳过。验证集用 Hit@4 选点，同分取验证 BCE 更低的轮次，同时记录 Hit@6。Hit@K 的分母是内部验证集中有病灶格子的 LR Region 数。

预训练 EUPE ConvNeXt-Tiny 接收原生 512×512 LR，取 stride 16 的 32×32 特征图，加 1×1 卷积输出每格分数。训练第三个 stage（含下采样）和输出头，学习率分别为 1e-5 和 1e-4，CUDA 前向用 BF16。每个格子对应原生 HR 上 256×256 的位置。稳定排序后截取前 K 格，Top4 与 Top6 使用相同 checkpoint 和顺序。

## 训练五折

从仓库目录执行。几何标签生成依赖 Shapely 2。

```bash
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry"
stamp=$(date +%Y%m%d_%H%M%S)
bash hr_selector/launch_5fold.sh "/data/hr_cache/eupe_selector_$stamp" \
  /data/cleanbaseline_hr_rank/lesion_annotations.zip
```

每折记录实际训练和验证 WSI ID、XML SHA-256、数据哈希、EUPE 版本、Hit@4、Hit@6 和模型权重。

## 导出 HR

将两套 Native512 原生数据的 `images_8192/` 放到各自的导出目录（或通过 `--train-root` 与 `--test-root` 指定完整原始导出）。训练取块器只需要 LR 与 XML。导出会检查该折 checkpoint 的数据哈希和监督范围，从配对 HR 图像裁出 PNG，写完全部 tile 后发布 `index.json`。

```bash
"$TRAIN_PYTHON" -B -u -m E2E_CleanBaseline.hr_selector.selector build-cache \
  --fold 0 --checkpoint "/data/hr_cache/eupe_selector_$stamp/fold_0/selector.pt" \
  --k 4 --cache-dir "/data/hr_cache/eupe_top4_${stamp}_fold0"
```

使用独立目录和 `--k 6` 可导出同一权重的 Top6。现有 WSI 分类入口固定读 Top4，Top6 分类需独立接入和最大 Bag 验证。比较时先固定每个 LR 的 HR 数量，用旧 ResNet Top4 对照 EUPE Top4，然后用同一 EUPE 权重比较 Top4 和 Top6。
