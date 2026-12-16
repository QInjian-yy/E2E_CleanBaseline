# C 组 ImageNet ConvNeXt-Tiny 面积软标签取块器

每折沿用 Seed123 外层 Train 与旧 EUPE checkpoint 保存的内部 Train/Val WSI。训练前同时核对数据和 XML 哈希、复算分组划分。缺少有效 XML 的阳性 WSI 跳过并记数。模型输入为按 ImageNet RGB 均值和标准差归一化的原生 512×512 LR。torchvision 的 `features[:6]` 对应前三个 Stage 及下采样。索引 0–3 冻结，4–5 与 384→1 的卷积头参与训练，输出为 32×32。

每格软标签是候选 HR 和病灶在 Level 0 的精确交集面积除以候选格面积。XML 排除区沿用 EUPE 的处理。BCE 正例权重为内部 Train 的负质量除以正质量。每折从同一份官方 ImageNet-1K 权重开始并重建卷积头，使用 BF16 和 AdamW，最多 50 轮，内部 Val Region Hit@4 同分时按较低 Val Loss 选点，耐心值 10。

## GPU-3090 运行

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry"
export CUDA_VISIBLE_DEVICES=0
reference=/data/hr_cache/eupe_selector_20261215_104307
xml=/data/cleanbaseline_hr_rank/lesion_annotations.zip
"$TRAIN_PYTHON" -B -u -m E2E_CleanBaseline.hr_selector_imagenet_soft.selector smoke \
  --reference "$reference" --annotations "$xml" --data-root /data/CAMELYON16
name=imagenet_convnext_tiny_soft_c_50ep_p10_seed1_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
screen -L -Logfile "/data/hr_cache/${name}.screen.log" -dmS "$name" \
  bash hr_selector_imagenet_soft/launch_5fold.sh "/data/hr_cache/$name" "$xml" "$reference"
tail -f "/data/hr_cache/$name/train.log"
```

串行队列依次训练五折、使用每折最佳权重独立导出 6,531 个 Region 的 Top6 坐标，再运行五种方案的配对诊断。坐标使用 `hr_selector/crop_hr.py` 的计划格式。Top4 为同一 Top6 顺序的前四项，推理只读取 LR、checkpoint 和数据清单。队列持有项目训练锁。

每轮保留结构化指标。每折保存实际 Train/Val ID、XML 与数据哈希、训练权重、训练轮数及最佳 Epoch。诊断使用外层 Train XML，分别汇总内部 Train、内部 Val 和整个外层 Train。旧 EUPE Top4/Top6 均从原始 Top6 计划读取。Region 和 WSI 病灶保留率以已采样范围内病灶面积为分母，诊断另列完整 WSI XML 面积作分母的结果。WSI 的采样区与选中 HR 覆盖面积均使用几何并集。保留率与命中率按折等权平均。

C 组同时改变预训练和监督标签。与旧方案的差异用于比较取块质量，无法估计任一变量的单独效应。
