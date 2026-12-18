# CAMELYON16 端到端分类基线

EUPE-ConvNeXt-Tiny 将每张 512×512 的 LR Region 编码成向量，ABMILX 根据一张 WSI 的全部向量输出正常和肿瘤两类 logits。代码只拼接两个官方模型，使用标准 `CrossEntropyLoss`，自定义网络模块 **0 个**。

本仓库包含纯净版及[训练策略优化 v1](optimized_v1/README.md)。`data_support/` 内含两版共用的 `camil_data.py`、`wsi_data.py`、`native_data.py`、`augmentation.py` 和 `data_modes.py`。克隆本仓库即可安装两套入口。

## 固定的官方模型

- **EUPE-ConvNeXt-Tiny** 使用 Meta AI 的 2026 年发布版。源码固定为 `f6cdf04d82b97009941a27e9bed3ca17ac7e0366`。四个 stage 的块数为 `[3, 3, 9, 3]`，通道数为 `[96, 192, 384, 768]`。直接调用官方 `forward()`，其中全局空间均值及 LayerNorm 生成 `x_norm_clstoken`，原厂 `head` 已是 `Identity`。输入采用发布 README 的 RGB 均值 `(0.485, 0.456, 0.406)` 和标准差 `(0.229, 0.224, 0.225)`，保留 LR 原生 512×512 数组。[论文](https://arxiv.org/abs/2603.22387) · [固定版本源码](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/eupe/models/convnext.py) · [官方预处理](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/README.md#image-transforms)
- **EUPE 官方预训练权重**为 `facebook/EUPE-ConvNeXt-T/EUPE-ConvNeXt-T.pt`，Hugging Face revision `d500fe603e80e843ff492f9f1dad77c3158a84b9`，文件 SHA-256 `72f37eacd46cb7b4378ebcdb17de8710adbe5e8ae3c04448654a0d1b1c912b45`。加载与官方 Hub 工厂一致，全部骨干键成功载入，权重中额外的 8 个蒸馏投影键由官方骨干接口跳过。脚本对原始文件做 SHA-256 校验。[固定版本权重](https://huggingface.co/facebook/EUPE-ConvNeXt-T/blob/d500fe603e80e843ff492f9f1dad77c3158a84b9/EUPE-ConvNeXt-T.pt) · [官方加载代码](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/eupe/hub/backbones.py)
- **ABMILX** 使用 NeurIPS 2025 官方 `DAttentionX`，源码固定为 `cb0fd82b37f5b7efa65a831e61600d470a025d71`。沿用官方 `r18_brca_subtyping.yaml` 的端到端分类设置，内部维度 256，8 个头，GELU，dropout 0.25，MIL LayerNorm 和无偏置线性层，启用 MHLA 和 Attention Plus，使用 PyTorch SDPA。官方其余选项沿用发布配置及默认值，包括 MLP attention、`D=None`、`proj_drop=0`、关闭 FFN 和 `pad_v`。本项目的输入维度由 `encoder.embed_dim` 提供，类别数为 2。[NeurIPS 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eae33167166b44df7c929f70984c0c0b-Abstract-Conference.html) · [固定版本源码](https://github.com/DearCaat/E2E-WSI-ABMILX/blob/cb0fd82b37f5b7efa65a831e61600d470a025d71/modules/abmilx.py) · [官方分类配置](https://github.com/DearCaat/E2E-WSI-ABMILX/blob/cb0fd82b37f5b7efa65a831e61600d470a025d71/config/e2e/r18_brca_subtyping.yaml)

## 数据和训练

`protocol/` 来自原 `C16_Seed123_Run_Kit.tar.gz`，393 张 WSI、6,531 个 LR Region。协议、标签、来源索引和五折划分的 SHA-256 与既有实验一致。仓库内的加载器验证两套 Native512 导出的清单和验证报告，只读取 LR 图像。训练沿用原 LR 增强，Val / Test 保持原图并使用 EUPE 归一化。划分使用切片 ID 分组，原官方 Test 导出也属于这 393 张 WSI。

```text
[N, 3, 512, 512] → EUPE.forward() → [N, 768] → unsqueeze → [1, N, 768]
                 → ABMILX → [1, 2] → Cross Entropy (标签 [1]) → 标量
```

每步处理一张 WSI。`encoder_chunk_size: null` 时 EUPE 一次接收该切片的全部 `[N, 3, 512, 512]` 图像，再执行一次 ABMILX、一次 CE 和一次优化器更新。CE 用 FP32 计算。新实验通过 `launch_fast.sh` 默认启用 12 GiB FastRAM、关闭梯度重算并保留整批编码。历史配置未声明运行时选项时仍沿用原行为。复评使用 Fit 保存的配置。[FastRAM 设置、验证和性能日志](docs/FASTRAM_TRAINING.md)

`config.yaml` 默认用 AdamW、50 个 epoch、BF16、训练随机种子 1，编码器和 MIL 学习率分别为 `1e-5`、`2e-4`。默认训练整个编码器。`encoder_trainable: last_stage` 可选，只训练最后一个下采样层、最后一个 stage 和读出 LayerNorm，编码器仍参与反向传播。

| 组件 | 总参数 | 默认可训练参数 |
| --- | ---: | ---: |
| EUPE | 27,820,128 | 27,820,128 |
| ABMILX | 266,849 | 266,849 |
| 合计 | 28,086,977 | 28,086,977 |

## 新服务器安装

新检出使用以下路径。已有检出的服务器进入该目录执行 `git pull --ff-only`。

```bash
mkdir -p /home/ubuntu/projects
cd /home/ubuntu/projects
git clone https://github.com/QInjian-yy/E2E_CleanBaseline.git
cd /home/ubuntu/projects/E2E_CleanBaseline
```

使用 Python 3.10、Git、能运行 CUDA 12.1 wheel 的 NVIDIA 驱动。后台训练和数据迁移分别使用 `screen` 和 `rsync`。Python 3.10.0、PyTorch **2.4.1**、torchvision **0.19.1** 和 CUDA **12.1** 来自首次成功五折的 `run.json`，其余直接依赖也按该记录锁定。 [首次五折环境](first/eupe_abmilx_s123_20261208_170713/run.json) · [PyTorch 2.4.1 安装版本](https://pytorch.org/get-started/previous-versions/#v241)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'pip>=23'
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.1 torchvision==0.19.1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -B -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -B -m E2E_CleanBaseline.prepare_official
```

`prepare_official` 将固定版本的 EUPE、ABMILX 及原始权重保存到 `official/`，并校验权重 SHA-256。两套入口复用这些文件。数据、预训练权重、checkpoint、运行目录和缓存保存在实验机。

### 迁移 Native512 LR 数据

两套入口默认从 `/data/CAMELYON16` 读取两套原始 Native512 导出。训练清单的 `Manifests` 用大写 M，测试清单的 `manifests` 用小写 m。每份清单和原始 `verification/report.json` 必须保留原始字节，启动时会核验 SHA-256。历史协议和运行记录保留其出处路径，数据根由当前命令或拟合时保存的配置解析。

| 导出目录（在 `/data/CAMELYON16` 下） | 必需相对路径 | 数量或大小 |
| --- | --- | ---: |
| `c16_native_l1_8192_l5_512_tissue20_jpg90_nonoverlap_v2_train` | `images_512/` | 4,343 张 LR 图像，目录字节数在源服务器统计 |
| 同上 | `Manifests/patch_manifest.csv` | 1,134,881 B |
| 同上 | `verification/report.json` | 791,636 B |
| `c16_native_l1_8192_l5_512_tissue20_jpg90_nonoverlap_v2_test` | `images_512/` | 2,188 张 LR 图像，目录字节数在源服务器统计 |
| 同上 | `manifests/patch_manifest.csv` | 文件字节数在源服务器统计 |
| 同上 | `verification/report.json` | 文件字节数在源服务器统计 |

Train 的两份元数据大小来自 SHA-256 匹配的原文件。实际容量用下面的 `du` 统计。两版都走 LR-only 路径，`/data/hr_cache` 是后续实验的预留位置。

先在新服务器准备可写的数据目录。

```bash
mkdir -p /data/CAMELYON16
```

在旧服务器上执行以下命令，先显示六项的字节数，再将 `NEW_3090_HOST` 换成新服务器 SSH 地址后传输。若 SSH 端口非 22，在 `rsync` 参数中添加 `-e 'ssh -p 实际端口'`。

```bash
source_root=/media/ub/shidang_plu/MT/py_project/yujian/double_wsi/CAMELYON16_WSI_DATA
train=c16_native_l1_8192_l5_512_tissue20_jpg90_nonoverlap_v2_train
test=c16_native_l1_8192_l5_512_tissue20_jpg90_nonoverlap_v2_test
files=(
  "$source_root/./$train/images_512/"
  "$source_root/./$train/Manifests/patch_manifest.csv"
  "$source_root/./$train/verification/report.json"
  "$source_root/./$test/images_512/"
  "$source_root/./$test/manifests/patch_manifest.csv"
  "$source_root/./$test/verification/report.json"
)
du -sb -- "${files[@]}"
rsync -aR --partial --info=progress2 --stats \
  "${files[@]}" 'ubuntu@NEW_3090_HOST:/data/CAMELYON16/'
```

### 验证入口和数据

从新服务器的仓库目录激活 `.venv`。第一项校验真实清单、报告、LR 图像路径和尺寸，后两项用合成图像验证模型与训练步骤。

```bash
source .venv/bin/activate
python -B -m E2E_CleanBaseline.dataset --data-root /data/CAMELYON16
python -B -m E2E_CleanBaseline.smoke_test --device cuda:0
python -B -m E2E_CleanBaseline.optimized_v1.verify --device cuda:0
```

两版拟合入口均支持 `--data-root` 和分别指定的 `--train-root`、`--test-root`。测试默认沿用对应拟合记录的根目录。迁移已生成 checkpoint 的测试可传入新根目录，协议、清单及报告的哈希须与原拟合记录一致。

## 单折训练与测试

```bash
python -B -u -m E2E_CleanBaseline.train fit --fast-runtime --fold 0 --run eupe_abmilx_s123_f0 --device cuda:0 --data-root /data/CAMELYON16
python -B -u -m E2E_CleanBaseline.train test --run eupe_abmilx_s123_f0
```

`fit` 逐轮记录 Val AUC 并保存最高值对应的 checkpoint，同分取最早的 epoch。`test` 读取 `fit` 保存的配置、数据来源和该 checkpoint。

## 五折训练与测试

```bash
run="eupe_abmilx_s123_$(date +%Y%m%d_%H%M%S)"
bash launch_fast.sh baseline "$run" --device cuda:0 --data-root /data/CAMELYON16
```

在服务器后台运行同一入口可以用下面的 `screen` 命令。

```bash
run="eupe_abmilx_s123_$(date +%Y%m%d_%H%M%S)"
log="$PWD/runs/${run}.log"
mkdir -p runs
touch "$log"
CUDA_VISIBLE_DEVICES=0 TRAIN_PYTHON="$PWD/.venv/bin/python" \
  screen -L -Logfile "$log" -dmS "$run" bash launch_fast.sh baseline "$run" --device cuda:0 --data-root /data/CAMELYON16
tail -f "$log"
```

优化 v1 使用同一环境和数据，从[优化版启动说明](optimized_v1/README.md#独立仓库中的启动方式)选择五折入口。

训练先完成五折。测试输出每折 AUC、ACC、BACC、Sensitivity、Specificity、F1，以及五折均值和样本标准差。AUC 使用肿瘤类别 softmax 概率，其他分类指标使用 logits 的 `argmax`，阳性类别为 1。

- `runs/<run>/run.json` 记录固定配置、源码版本、权重、数据哈希和环境。
- `runs/<run>/fold_<n>/epochs.jsonl` 记录每轮验证和资源指标，`best.pt` 和 `best_val_predictions.csv` 保存最佳权重和对应验证预测。
- `fit_resources.jsonl` 和 `test_resources.jsonl` 记录配置、跨折与进程退出前的缓存状态。
- `runs/<run>/fold_<n>/test_predictions.csv` 与 `test_summary.json` 记录逐张 WSI 预测及汇总指标。`test_summary.json` 位于运行根目录。

## 首次 Seed123 五折结果

`eupe_abmilx_s123_20261208_170713` 已在 RTX 3090 上完成，每折 50 轮，训练随机种子为 1，当时每 4 个 Region 做一次 EUPE 前向。393 张 WSI 的逐张预测与测试汇总一致。下表为外层 Test 的五折均值 ± 样本标准差。[测试汇总](first/eupe_abmilx_s123_20261208_170713/test_summary.json) · [选点记录](first/eupe_abmilx_s123_20261208_170713/fit_summary.json) · [实际运行配置与环境](first/eupe_abmilx_s123_20261208_170713/run.json)

| AUC | ACC | BACC | Sensitivity | Specificity | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7060 ± 0.0767 | 0.6310 ± 0.0435 | 0.6111 ± 0.0791 | 0.5000 ± 0.3078 | 0.7223 ± 0.1646 | 0.4644 ± 0.2693 |

`first/eupe_abmilx_s123_20261208_170713/` 保留配置、五折日志和逐张预测。训练生成的 `best.pt` 保存在实验机，预训练权重由 `prepare_official.py` 获取。

## 第一个实验周期对照

整批优化版的 Encoder LR `2.5e-6` 和 `1e-5` 两组均已完成。五折最佳 Val AUC 均值分别为 0.6742 和 0.6825，首次纯净版为 0.7650。两组的完整 Test 指标、逐折日志和预测已归档。[第一个实验周期](first/README.md)

同周期另一次全量微调、整批输入运行在 Fold 3 第 20 轮中断。前三折最佳 Val AUC 均值为 0.7472，低于首次纯净版对应三折的 0.7793，因此没有恢复剩余训练。前三折部分 Test AUC 为 0.7290 ± 0.0322；这不是五折结果，也未用于决定是否续训。[中断实验与完整阶段记录](first/eupe_abmilx_s123_full_bag_20261210_093957_incomplete/README.md)

### 整批输入与部分微调

| 实验 | 最佳 Val AUC | Test AUC | Test BACC |
| --- | ---: | ---: | ---: |
| [LR-only，Encoder LR 2.5e-6](first/eupe_abmilx_partial4_s123_20261210_153930-lr-enc2p5e6/README.md) | 0.6808 ± 0.0520 | 0.6110 ± 0.0643 | 0.5590 ± 0.0818 |
| [LR-only，Encoder LR 1e-5](first/eupe_abmilx_partial4_s123_20261210_153930-lr-enc1e5/README.md) | 0.7150 ± 0.0673 | 0.6482 ± 0.0939 | 0.6124 ± 0.0963 |
| [LR+HR，Encoder LR 2.5e-6](first/eupe_abmilx_partial4_s123_20261210_153930-lrhr-enc2p5e6/README.md) | 0.8675 ± 0.0419 | 0.8448 ± 0.0691 | 0.7667 ± 0.0425 |

指标为五折均值 ± 样本标准差。LR-only 两组每折 50 轮，LR+HR 组实际为 50/30/30/30/30 轮。[第一个实验周期的完整记录](first/README.md)

## 第二个实验周期对照

第四至第六组及第十组使用 LR + 4HR，第七至第九组及第十一组使用预选 4HR-only。各组均部分微调 EUPE，五折各训练 50 轮。下表为五折均值 ± 样本标准差。[第二个实验周期的完整记录](second/README.md)

| 实验 | 最佳 Val AUC | Test AUC | Test BACC | Test 肿瘤召回 |
| --- | ---: | ---: | ---: | ---: |
| [第四组，Encoder LR 1e-5](second/eupe_abmilx_lrhr_enc1e5_fast_20261211_184928/README.md) | 0.8653 ± 0.0367 | 0.8504 ± 0.0669 | 0.7979 ± 0.0768 | 0.7375 ± 0.0171 |
| [第五组，Encoder LR 2.5e-6](second/eupe_abmilx_lrhr_enc2p5e6_fast_g5_20261212_073045/README.md) | 0.8680 ± 0.0422 | 0.8367 ± 0.0595 | 0.7862 ± 0.0394 | 0.6875 ± 0.0699 |
| [第六组，LR + 4HR，Encoder LR 5e-6](second/eupe_abmilx_lrhr_enc5e6_fast_g6_20261212_221248/README.md) | 0.8673 ± 0.0368 | 0.8423 ± 0.0669 | 0.8121 ± 0.0378 | 0.7188 ± 0.1105 |
| [第七组，4HR-only，Encoder LR 1e-5](second/eupe_abmilx_hr_enc1e5_fast_g7_20261213_064624/README.md) | 0.8705 ± 0.0495 | 0.8395 ± 0.0750 | 0.7960 ± 0.0561 | 0.6562 ± 0.0383 |
| [第八组，4HR-only，Encoder LR 5e-6](second/eupe_abmilx_hr_enc5e6_fast_g8_20261213_123619/README.md) | 0.8694 ± 0.0490 | 0.8380 ± 0.0758 | 0.7824 ± 0.0640 | 0.6375 ± 0.0568 |
| [第九组，4HR-only，Encoder LR 2.5e-6](second/eupe_abmilx_hr_enc2p5e6_fast_g9_20261213_193307/README.md) | 0.8705 ± 0.0470 | 0.8498 ± 0.0810 | 0.7822 ± 0.0734 | 0.7438 ± 0.1022 |
| [第十组，LR+4HR，Encoder LR 5e-6，种子 2](second/eupe_abmilx_lrhr_enc5e6_fast_g10_seed2_20261214_005743/README.md) | 0.8506 ± 0.0416 | 0.8333 ± 0.0565 | 0.7793 ± 0.0590 | 0.6875 ± 0.0442 |
| [第十一组，4HR-only，Encoder LR 5e-6，种子 2](second/eupe_abmilx_hr_enc5e6_fast_g11_seed2_20261214_005743/README.md) | 0.8464 ± 0.0391 | 0.8542 ± 0.0614 | 0.7848 ± 0.0518 | 0.6937 ± 0.1022 |
| [G12 4HR + Rank，种子 1](second/eupe_abmilx_hr_rank_enc5e6_fast_g12_seed1_20261214_151210/README.md) | 0.8709 ± 0.0489 | 0.8346 ± 0.0401 | 0.7738 ± 0.0423 | 0.6375 ± 0.0927 |
| [G13 4HR + Rank，种子 2](second/eupe_abmilx_hr_rank_enc5e6_fast_g13_seed2_20261214_151210/README.md) | 0.8718 ± 0.0425 | 0.8467 ± 0.0661 | 0.8002 ± 0.0905 | 0.7500 ± 0.0312 |
| [G14 LR + 4HR + Rank，种子 1](second/eupe_abmilx_lrhr_rank_enc5e6_fast_g14_seed1_20261214_211003/README.md) | 0.8749 ± 0.0392 | 0.8613 ± 0.0613 | 0.7733 ± 0.0568 | 0.7188 ± 0.1697 |
| [G15 LR + 4HR + Rank + 区域内交叉注意力，种子 1](second/eupe_abmilx_lrhr_rank_crossattn_g15_seed1_20261215_152821/README.md) | 0.8754 ± 0.0359 | 0.8515 ± 0.0748 | 0.7628 ± 0.0913 | 0.7438 ± 0.0407 |
| [G16 LR + EUPE Top4，种子 1](second/eupe_abmilx_lrhr_enc5e6_eupe_top4_g16_seed1_20261216_010216/README.md) | 0.8490 ± 0.0317 | 0.8027 ± 0.0311 | 0.7277 ± 0.0406 | 0.6438 ± 0.1027 |
| [G17 LR + 旧 Top4 + Rank，种子 2](second/eupe_abmilx_lrhr_rank_enc5e6_fast_g17_seed2_20261216_162321/README.md) | 0.8586 ± 0.0426 | 0.8227 ± 0.0863 | 0.7785 ± 0.0738 | 0.6125 ± 0.0900 |
| [G18 LR + 旧 Top4 + Rank + FiLM，种子 2](second/eupe_abmilx_lrhr_rank_film_g18_seed2_20261217_010525/README.md) | 0.8515 ± 0.0553 | 0.8469 ± 0.0574 | 0.7891 ± 0.0394 | 0.6938 ± 0.0342 |
| [G19 LR + EUPE Top6，种子 1](second/eupe_abmilx_lrhr_enc5e6_eupe_top6_g19_seed1_20261217_105558/README.md) | 0.8659 ± 0.0324 | 0.8416 ± 0.0734 | 0.7487 ± 0.0801 | 0.6562 ± 0.1466 |
### DigestPath2019 迁移对照

| 实验 | 最佳 Val AUC | Test AUC | Test BACC | Test 召回率 |
| --- | ---: | ---: | ---: | ---: |
| [DigestPath2019 G4，LR + 4HR，Encoder LR 1e-5，种子 1](second/digestpath_g4_seed1_5fold_20261215_195143/README.md) | 0.9977 ± 0.0028 | 0.9955 ± 0.0029 | 0.9668 ± 0.0226 | 0.9530 ± 0.0421 |
