# CAMELYON16 端到端分类基线

EUPE-ConvNeXt-Tiny 将每张 512×512 的 LR Region 编码成向量，ABMILX 根据一张 WSI 的全部向量输出正常和肿瘤两类 logits。代码只拼接两个官方模型，使用标准 `CrossEntropyLoss`，自定义网络模块 **0 个**。

## 固定的官方模型

- **EUPE-ConvNeXt-Tiny** 使用 Meta AI 的 2026 年发布版。源码固定为 `f6cdf04d82b97009941a27e9bed3ca17ac7e0366`。四个 stage 的块数为 `[3, 3, 9, 3]`，通道数为 `[96, 192, 384, 768]`。直接调用官方 `forward()`，其中全局空间均值及 LayerNorm 生成 `x_norm_clstoken`，原厂 `head` 已是 `Identity`。输入采用发布 README 的 RGB 均值 `(0.485, 0.456, 0.406)` 和标准差 `(0.229, 0.224, 0.225)`，保留 LR 原生 512×512 数组。[论文](https://arxiv.org/abs/2603.22387) · [固定版本源码](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/eupe/models/convnext.py) · [官方预处理](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/README.md#image-transforms)
- **EUPE 官方预训练权重**为 `facebook/EUPE-ConvNeXt-T/EUPE-ConvNeXt-T.pt`，Hugging Face revision `d500fe603e80e843ff492f9f1dad77c3158a84b9`，文件 SHA-256 `72f37eacd46cb7b4378ebcdb17de8710adbe5e8ae3c04448654a0d1b1c912b45`。加载与官方 Hub 工厂一致，全部骨干键成功载入，权重中额外的 8 个蒸馏投影键由官方骨干接口跳过。脚本对原始文件做 SHA-256 校验。[固定版本权重](https://huggingface.co/facebook/EUPE-ConvNeXt-T/blob/d500fe603e80e843ff492f9f1dad77c3158a84b9/EUPE-ConvNeXt-T.pt) · [官方加载代码](https://github.com/facebookresearch/EUPE/blob/f6cdf04d82b97009941a27e9bed3ca17ac7e0366/eupe/hub/backbones.py)
- **ABMILX** 使用 NeurIPS 2025 官方 `DAttentionX`，源码固定为 `cb0fd82b37f5b7efa65a831e61600d470a025d71`。沿用官方 `r18_brca_subtyping.yaml` 的端到端分类设置，内部维度 256，8 个头，GELU，dropout 0.25，MIL LayerNorm 和无偏置线性层，启用 MHLA 和 Attention Plus，使用 PyTorch SDPA。官方其余选项沿用发布配置及默认值，包括 MLP attention、`D=None`、`proj_drop=0`、关闭 FFN 和 `pad_v`。本项目的输入维度由 `encoder.embed_dim` 提供，类别数为 2。[NeurIPS 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eae33167166b44df7c929f70984c0c0b-Abstract-Conference.html) · [固定版本源码](https://github.com/DearCaat/E2E-WSI-ABMILX/blob/cb0fd82b37f5b7efa65a831e61600d470a025d71/modules/abmilx.py) · [官方分类配置](https://github.com/DearCaat/E2E-WSI-ABMILX/blob/cb0fd82b37f5b7efa65a831e61600d470a025d71/config/e2e/r18_brca_subtyping.yaml)

## 数据和训练

`protocol/` 来自原 `C16_Seed123_Run_Kit.tar.gz`，393 张 WSI、6,531 个 LR Region。协议、标签、来源索引和五折划分的 SHA-256 与既有实验一致。旧数据加载器验证两套 Native512 导出的清单和验证报告，只读取 LR 图像。训练沿用父项目的 LR 增强，Val / Test 保持原图并使用 EUPE 归一化。划分使用切片 ID 分组，原官方 Test 导出也属于这 393 张 WSI。

```text
[N, 3, 512, 512] → EUPE.forward() → [N, 768] → unsqueeze → [1, N, 768]
                 → ABMILX → [1, 2] → Cross Entropy (标签 [1]) → 标量
```

每步处理一张 WSI，收齐全部特征后执行一次 ABMILX、一次 CE 和一次优化器更新。编码器默认每 4 个 Region 做一段前向，训练时用 PyTorch activation checkpointing 在反向时重算该段。CE 用 FP32 计算。

`config.yaml` 默认用 AdamW、50 个 epoch、BF16、训练随机种子 1，编码器和 MIL 学习率分别为 `1e-5`、`2e-4`。默认训练整个编码器。`encoder_trainable: last_stage` 可选，只训练最后一个下采样层、最后一个 stage 和读出 LayerNorm，编码器仍参与反向传播。

| 组件 | 总参数 | 默认可训练参数 |
| --- | ---: | ---: |
| EUPE | 27,820,128 | 27,820,128 |
| ABMILX | 266,849 | 266,849 |
| 合计 | 28,086,977 | 28,086,977 |

## 安装与本机检查

本目录作为 `E2E_MetaSR/E2E_CleanBaseline/` 使用。父项目提供 `camil_data.py`、`wsi_data.py`、`native_data.py`、`augmentation.py` 和 `data_modes.py` 这五个数据读取文件。

命令从包含 `E2E_CleanBaseline/` 的 `E2E_MetaSR` 根目录执行。准备 Git 和 Python，官方 EUPE 推荐 Python 3.11 或更新版本。先为服务器驱动选配套的 PyTorch ≥2.7.1 和 torchvision，然后安装其余依赖。下面是 CUDA 12.8 wheel 的安装示例。[PyTorch 配套版本](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r E2E_CleanBaseline/requirements.txt
python -B -m E2E_CleanBaseline.prepare_official
python -B -m E2E_CleanBaseline.smoke_test --device cuda:0
```

`prepare_official` 下载固定版本的 EUPE 源码、ABMILX 及其直接运行依赖源码，以及原始 EUPE 权重，都保存到 `official/`。ABMILX 使用 `sdpa_type=torch`，依赖 `timm` 和 `einops`，可直接使用 PyTorch 的 SDPA。`official/` 和 `runs/` 由本目录的 Git 忽略规则管理。

本机 RTX 3060 Laptop GPU 上验证了 `N=1、5` 的 512 前向，以及协议最大 `N=61` 的 BF16 前向、FP32 CE、反向和 AdamW 更新。180 个可训练编码器参数张量均收到梯度。PyTorch CUDA 峰值分配约 1.75 GiB。本机另用合成数据验证了单折最佳 checkpoint 选择、重载和六项指标计算。验证环境为 Python 3.10.0、PyTorch `2.13.0+cu130`、torchvision `0.28.0+cu130`、timm `0.9.8` 和 einops `0.8.2`。

## 单折训练与测试

缺省使用 `protocol/dataset_sources.json` 记录的服务器原始导出根目录。若服务器上的数据位置不同，在 `fit` 命令添加 `--train-root /path/to/native512_train --test-root /path/to/native512_test`。两套导出都需要保留 `images_512/` 和 `verification/report.json`，原始 Train 清单为 `Manifests/patch_manifest.csv`，原始 Test 清单为 `manifests/patch_manifest.csv`。各折 Train、Val、Test 列表由 `protocol/` 决定。

```bash
python -B -u -m E2E_CleanBaseline.train fit --fold 0 --run eupe_abmilx_s123_f0 --device cuda:0
python -B -u -m E2E_CleanBaseline.train test --run eupe_abmilx_s123_f0
```

`fit` 逐轮记录 Val AUC 并保存最高值对应的 checkpoint，同分取最早的 epoch。`test` 读取 `fit` 保存的配置、数据来源和该 checkpoint。

## 五折训练与测试

```bash
run="eupe_abmilx_s123_$(date +%Y%m%d_%H%M%S)"
bash E2E_CleanBaseline/launch_5fold.sh "$run" --device cuda:0
```

在服务器后台运行同一入口可以用下面的 `screen` 命令。

```bash
run="eupe_abmilx_s123_$(date +%Y%m%d_%H%M%S)"
log="E2E_CleanBaseline/runs/${run}.log"
mkdir -p E2E_CleanBaseline/runs
screen -L -Logfile "$log" -dmS "$run" bash E2E_CleanBaseline/launch_5fold.sh "$run" --device cuda:0
tail -f "$log"
```

训练先完成五折。测试输出每折 AUC、ACC、BACC、Sensitivity、Specificity、F1，以及五折均值和样本标准差。AUC 使用肿瘤类别 softmax 概率，其他分类指标使用 logits 的 `argmax`，阳性类别为 1。

- `runs/<run>/run.json` 记录固定配置、源码版本、权重、数据哈希和环境。
- `runs/<run>/fold_<n>/epochs.jsonl` 和 `best.pt` 记录每轮验证与最佳 checkpoint。
- `runs/<run>/fold_<n>/test_predictions.csv` 与 `test_summary.json` 记录逐张 WSI 预测及汇总指标。`test_summary.json` 位于运行根目录。

## 首次 Seed123 五折结果

`eupe_abmilx_s123_20261208_170713` 已在 RTX 3090 上完成，每折 50 轮，训练随机种子为 1。393 张 WSI 的逐张预测与测试汇总一致。下表为外层 Test 的五折均值 ± 样本标准差。[测试汇总](first/eupe_abmilx_s123_20261208_170713/test_summary.json) · [选点记录](first/eupe_abmilx_s123_20261208_170713/fit_summary.json) · [实际运行配置与环境](first/eupe_abmilx_s123_20261208_170713/run.json)

| AUC | ACC | BACC | Sensitivity | Specificity | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7060 ± 0.0767 | 0.6310 ± 0.0435 | 0.6111 ± 0.0791 | 0.5000 ± 0.3078 | 0.7223 ± 0.1646 | 0.4644 ± 0.2693 |

`first/eupe_abmilx_s123_20261208_170713/` 保留配置、五折日志和逐张预测。训练生成的 `best.pt` 保存在实验机，预训练权重由 `prepare_official.py` 获取。
