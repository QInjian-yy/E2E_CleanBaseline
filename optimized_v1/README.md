# EUPE + ABMILX 训练策略优化 v1

`eupe_abmilx_optimized_v1` 在 [已完成五折的纯净版](../first/eupe_abmilx_s123_20261208_170713/test_summary.json) 上只调整训练和评估策略。纯净版 Test AUC 为 0.706003 ± 0.076686。本版本的真实五折指标待服务器正式运行。

## 历史证据

旧路线的 0.876549 ± 0.035904 来自 `week6_experiments/s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737`。核对了归档的 `inputs/*train.py`、五折 `config.yaml`、`run_info.json`、`history.csv`、预测 CSV 和 `test_metrics.json`。旧启动器经 `multiscale_selector_rank_attention_train → multiscale_scaleproj_ablation_runner` 调用 `E2E_MultiScale_OptIn/multiscale_train.py`。`run_info.json` 记录的父仓库 commit 是 `079a232d`，该提交可核对 `train_e2e.py`、`engine.py` 和 `train_e2e_shared.py`。旧入口以独立归档为准，父仓库的 commit 记录本身不覆盖这个入口。运行时间和停点来自已下载的逐轮 CSV。

### 同配方编码器学习率对照

下表复算了五份 Test 预测。各组逐折 YAML、数据清单、划分、HR 缓存和预训练文件哈希一致。编码器 LR 取实际优化器构造逻辑，Head LR 四组均为 `2e-4`。

| 归档 | 初始 Encoder LR | Test AUC 均值 ± 样本标准差 |
| --- | ---: | ---: |
| `s123_sharpen_less_convnext_tiny_hdd_5fold_20261203_151818` | `1e-5` | 0.850691 ± 0.060550 |
| `s123_sharpen_less_convnext_enchalflr_hdd_5fold_20261204_005019` | `5e-6` | 0.857635 ± 0.048947 |
| `s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737` | `2.5e-6` | **0.876549 ± 0.035904** |
| `s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849` | `1.25e-6` | 0.847105 ± 0.054856 |

最优版 YAML 的 `encoder_lr: 1e-5` 是运行前配方。归档入口在 AdamW 初始化后乘 `0.25`，并在第一次 `step()` 前验证两组实际 LR。本版在优化器分组时直接设置 `2.5e-6`。该独立对照提供旧路线的证据，迁移到纯 LR EUPE + ABMILX 后的效果由本轮五折检验。

### 其余策略的证据和迁移依据

| 策略 | 已核对的历史证据与本次处理 |
| --- | --- |
| 最后一阶段微调 | 旧 ConvNeXt 的 ImageNet 骨干使用 `last_stage`，四档 LR 对照固定了这一范围。它支持复用微调范围，四档对照并未比较全量和部分微调。EUPE 独立读出 LayerNorm 位于 stage 之外，按本次指定范围冻结。 |
| AdamW、类别权重、平滑 | 旧配方联合使用这些策略。实际分组规则在 `multiscale_train.build_optimizer`，类别权重在 `train_e2e.configure_class_weights`，加权和平滑的 CE 在 `engine.classification_loss`。已核对的同配方档案给出联合证据。 |
| Plateau | `train_e2e_shared.build_scheduler` 以 `mode=min` 构造，实际 `train_fold` 调 `scheduler.step(val_result["loss"])`。Val loss 是无类权重、带平滑的交叉熵。旧 LR 对照共享这套调度。 |
| 早停与最佳轮次 | 旧代码从第 5 轮起检查 `Val AUC > reference + 0.001`，连续 12 轮无充分改善早停，并用相同条件保存 checkpoint。归档五折结束在第 21、22、22、30、23 轮，保存第 9、10、10、18、11 轮。新版保留旧早停计数，另外按全程严格最高的 Val AUC 保存权重，符合本次指定。 |
| BF16 与 Val AUC | 旧配方和纯净版都已经采用。BF16 保持，Val AUC 继续决定每折 checkpoint，Test 仅在五折拟合全部结束后运行。 |
| 动态阈值 | 同一 checkpoint 和同一组概率上独立复算了旧最佳版的双阈值结果。阈值全部由各折 `best_val_predictions.csv` 得到，并匹配保存值。旧 Test 平均 BACC 固定 0.5 为 **0.803859**，使用 Val 阈值为 **0.799058**，两折提高、一折相同、两折下降。阈值用于分类决策，AUC 来自连续概率。新版保存双口径以观察实际变化。 |

原最优版另有 `gradient_clip_norm: 1.0` 和 HR/AEM 路径。新版沿用纯净版的训练步骤，仅加入已指定的优化和评估策略。

## 完整配置差异

| 设置 | 已完成五折的纯净版 | 优化 v1 |
| --- | --- | --- |
| 网络及权重 | 原版 EUPE ConvNeXt-Tiny、Meta 官方权重、原版 ABMILX | 相同，复用 `../model.py` 的构建和前向函数 |
| ABMILX | 内部维度 256，8 个注意力头，2 类 | 相同 |
| 编码器微调范围 | 全部参数可训练 | 最后一个 stage 和对应 `downsample_layers[3]` 可训练 |
| 读出 LayerNorm | 可训练 | 独立的 `norm` 冻结，`norms[-1]` 是同一模块，官方读出计算照常执行 |
| Encoder / Head 初始 LR | `1e-5` / `2e-4` | `2.5e-6` / `2e-4` |
| AdamW | Encoder 与 MIL 两组，默认 `betas=(0.9,0.999)`、`eps=1e-8` | 按 Encoder 与 Head 各分 decay 和 no_decay，betas、eps 相同 |
| Weight decay | 每组 `0.01` | `p.ndim > 1` 用 `0.01`，`p.ndim <= 1` 用 `0` |
| 训练 CE | 无平滑、无类权重，FP32 | `label_smoothing=0.1`，每折仅按 Train 类别计数计算权重，FP32 |
| Val/Test CE | 无平滑、无类权重 | 平滑 `0.1`、无类权重，沿用历史评估语义 |
| LR 调度 | 固定 LR | ReduceLROnPlateau，Val loss、`mode=min`、`factor=0.5`、`patience=4`、各组 `min_lr=1e-6`、`threshold=1e-4` 相对比较、`cooldown=0`、`eps=1e-8` |
| 最大轮数 | 50 | 300 |
| 早停 | 完成固定轮数 | 第 5 轮起跟踪 Val AUC，`patience=12`，严格超过参考 `+0.001` 才重置 |
| 保存 checkpoint | 最高 Val AUC，同分取较早轮 | 同样从首轮取严格最高 Val AUC，早停使用独立计数 |
| 分类规则 | logits `argmax` | 保存固定 `p>=0.5` 和每折最佳 Val 概率搜索得到的 `p>=阈值` 结果，恰好 `p=0.5` 时固定阈值判为阳性 |
| 指标 | AUC、ACC、BACC、Sensitivity、Specificity、F1 | 同样六项并加入 Precision，逐折及两套五折均值和样本标准差 |
| 精度、输入、增强 | BF16、原生 LR 512×512、EUPE RGB 归一化及原始增强 | 相同，复用 `../dataset.py` 和仓库内的数据读取 |
| 样本规模和端到端流程 | 首次实验每步一张 WSI，每 4 个 Region 编码，所有特征统一送 MIL | 每步一张 WSI，EUPE 一次编码全部 Region，反向重算整批编码并更新最后一段 Encoder 和 ABMILX |
| 划分和种子 | Seed123 五折，训练 seed=1，393 张 WSI、6,531 个 LR Region | 相同，直接读取原 `protocol/` 并核验清单 |

类别权重使用 `n/(2×该类数量)` 后除以两个权重的算术平均值。五折 Train 正常/肿瘤计数依次为 `140/96`、`139/96`、`139/96`、`140/96`、`141/96`。单 WSI 步使用历史 `CrossEntropyLoss` 的 `mean` 语义，分母是当前真实类的权重。在无平滑时这个权重会抵消，带 `0.1` 平滑时非目标类项仍受两类权重比例影响。实验保持该历史行为。

动态阈值候选为 `0`、`0.5`、`1` 加相邻唯一分数的中点。按 BACC、两类召回中的较小者、距 `0.5` 的接近程度依次比选，仍同分取较小的阈值。拟合阶段保存最佳验证轮同一次前向的 `slide_id`、标签和概率。测试入口只读取已经保存的阈值和权重，并核对原始数据出处与折号。

## 结构与验证

```text
整张 WSI [N,3,512,512]
  EUPE 一次接收全部 N 个 Region 并经过四个 stage
  [N,96,128,128] → [N,192,64,64] → [N,384,32,32] → [N,768,16,16]
  官方全局读出 [N,768] → [1,N,768]
  ABMILX 内部投影 [1,N,256] → MHLA [1,8,N,32]
  Attention Plus [1,8,N,1] → [1,8,1,N] 注意力权重
  池化与原版投影 [1,256] → logits [1,2] → FP32 CE 标量
```

| 参数 | 纯净版总量 | 纯净版可训练 | 优化版总量 | 优化版可训练 |
| --- | ---: | ---: | ---: | ---: |
| EUPE | 27,820,128 | 27,820,128 | 27,820,128 | 15,470,592 |
| ABMILX | 266,849 | 266,849 | 266,849 | 266,849 |
| 合计 | 28,086,977 | 28,086,977 | 28,086,977 | 15,737,441 |

`verify.py` 用官方权重检查相同随机种子下的模块树、193 个 state_dict 张量、`N=1、5、61` 的形状和 eval logits。测试检查 EUPE 单次收到全部 Region，在 CUDA 上用 `N=61` 验证反向、AdamW 更新和冻结参数，并打印 PyTorch 峰值显存。

短跑用合成的 512×512 PNG 和真实训练入口跑了五折、每折两轮，成功保存 Val 最优权重、阈值、双口径 Test 预测和五折汇总。另用受控序列验证了 Plateau 降率、下限和早停，手算核对 FP32 加权平滑 CE。测试追踪确认类权重只访问 Train 数据，阈值函数只在拟合后的 Val 预测上调用。原始协议的 Train/Val/Test 切片无重叠。Seed123 使用切片 ID 作分组代理，当前可核对的是切片级独立性。真实数据上的五折性能及 RTX 3090 正式训练资源用量仍待测量。

## 独立仓库中的启动方式

从[仓库首页](../README.md#新服务器安装)安装 CUDA 12.1 的固定环境、准备官方权重并校验两套 Native512 LR 导出。已有的克隆执行 `git pull --ff-only` 即可取得本目录。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
.venv/bin/python -B -m E2E_CleanBaseline.optimized_v1.verify --device cuda:0
```

在 RTX 3090 所在的服务器终端启动五折。进程使用同一张可见 GPU，串行完成全部拟合后顺序测试。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
run="eupe_abmilx_optimized_v1_$(date +%Y%m%d_%H%M%S)"
runs="$PWD/optimized_v1/runs"
log="$runs/$run.log"
mkdir -p "$runs"
touch "$log"
CUDA_VISIBLE_DEVICES=0 TRAIN_PYTHON="$PWD/.venv/bin/python" \
  screen -L -Logfile "$log" -dmS "$run" \
  bash optimized_v1/launch_5fold.sh "$run" --device cuda:0 --data-root /data/CAMELYON16
printf 'Screen %s\nLog %s\n' "$run" "$log"
```

查看日志、指标和资源。另开终端时，把 `$run` 换为此次启动给出的名字。

```bash
tail -n 50 -F "optimized_v1/runs/$run.log"
.venv/bin/python -B -m E2E_CleanBaseline.optimized_v1.report "$run"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
free -h
ps -eo pid,ppid,stat,%cpu,%mem,rss,etime,args | grep '[E]2E_CleanBaseline.optimized_v1.train'
screen -ls
```

输出位于 `optimized_v1/runs/<run>/`。`run.json` 记录实际环境、配置和哈希，`fit_summary.json` 记录已完成的五个拟合结果。每折保留 `epochs.jsonl`、`best.pt`、`fit_metrics.json`、`best_val_predictions.csv`、`test_predictions.csv` 和 `test_metrics.json`。`test_summary.json` 包含两种阈值口径的逐折指标、均值和样本标准差。

## Encoder 学习率对照

[学习率对照配置](config_encoder_lr_1e-5.yaml) 将整批优化版的 Encoder 初始学习率从 `2.5e-6` 调到 `1e-5`。旧四档学习率对照中，这两档的五折最佳 Val AUC 均值分别为 0.8611 和 0.8678。本轮依据同一 Seed123 五折的 Val AUC 比较两档学习率。

使用现有五折脚本，在设备参数后传入 `--config optimized_v1/config_encoder_lr_1e-5.yaml`。并行运行时为学习率对照使用独立检出和 Screen 会话。
