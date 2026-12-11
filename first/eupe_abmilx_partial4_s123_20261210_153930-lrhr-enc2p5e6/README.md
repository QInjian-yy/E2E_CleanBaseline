# 部分微调，LR+HR，Encoder LR 2.5e-6

本组评估在整批 LR 输入上加入分折预选的 HR crop。与同学习率 LR-only 对照相比，输入增加了预选 HR crop，同时四折的训练预算从 50 轮缩短至 30 轮。两组差异包含输入协议和轮数差异。

LR `[N,3,512,512]` 和该折缓存的 HR `[4N,3,256,256]` 分别由同一个官方 EUPE 编码成 `[N,768]` 和 `[4N,768]`，按 Region 交错合成 `[1,5N,768]`，送入官方 ABMILX 得到 `[1,2]`。每个 LR Region 的四个 HR crop 来自预先生成的分折缓存，训练配对使用同一套增强参数。

仅微调 EUPE 的最后一个 Stage 和对应下采样层，冻结原生读出 LayerNorm，训练 ABMILX 全部参数。总参数 28,086,977，可训练参数 15,737,441。WSI batch size 为 1，Encoder 整批前向，梯度检查点开启。BF16、普通交叉熵、AdamW（weight decay `0.01`）、Head LR `2e-4`，Seed123 五折和训练 seed `1`。训练沿用原图像增强，Val/Test 关闭随机增强。每折用最高 Val AUC 选择权重，AUC 使用连续肿瘤类概率，其余指标使用 logits 的 argmax（对应固定 0.5 阈值）。

北京时间 2026-12-11 05:30:56 启动，2026-12-11 17:00:41 写入最后一轮训练记录，拟合历时约 11 小时 30 分钟。Test 汇总写入时间为 2026-12-11 17:05:36。RTX 3090 的 `nvidia-smi` 在训练过程中观测到该进程占用约 6,764 MiB。该单次观测未测量峰值。

运行代码提交为 `b20023a3899782c325b8b61b1440f7a1d361478b`。[初始配置](config.yaml) · [运行环境和数据哈希](run.json) · [训练日志](train.log) · [测试日志](test.log) · [官方模型来源](../../README.md#固定的官方模型)

本次 Fold 0 运行 50 轮，Fold 1 训练至第 30 轮后收尾，Fold 2–4 由接续脚本调用同一训练函数，各运行 30 轮。`config.yaml` 和 `run.json` 保留初始配置，其中 `epochs: 50`。实际轮数见 [epoch_schedule.json](epoch_schedule.json)。[接续日志](continuation.log)保留首次接续因 Python 环境缺少 `os.pidfd_open` 而失败的记录，修正后完成剩余训练和三组 Test。

以下命令对应本次运行的 Fit 和 Test 入口。实际 Test 由接续脚本调用。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
PYTHON="$HOME/miniconda3/envs/wsi/bin/python"
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train fit \
  --run eupe_abmilx_partial4_s123_20261210_153930-lrhr-enc2p5e6 --config partial_tuning/config_lrhr_2p5e6.yaml \
  --device cuda:0 --data-root /data/CAMELYON16
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train test \
  --run eupe_abmilx_partial4_s123_20261210_153930-lrhr-enc2p5e6 --device cuda:0 --data-root /data/CAMELYON16
```

| Fold | 实跑轮数 | 最佳轮 | Val AUC | Test AUC | Test ACC | Test BACC | Test Sensitivity | Test Specificity | Test Precision | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50 | 48 | 0.9119 | 0.8111 | 0.8333 | 0.8064 | 0.6563 | 0.9565 | 0.9130 | 0.7636 |
| 1 | 30 | 23 | 0.9089 | 0.8278 | 0.7089 | 0.7254 | 0.8125 | 0.6383 | 0.6047 | 0.6933 |
| 2 | 30 | 29 | 0.8191 | 0.9136 | 0.7722 | 0.7886 | 0.8750 | 0.7021 | 0.6667 | 0.7568 |
| 3 | 30 | 26 | 0.8370 | 0.7560 | 0.7215 | 0.7161 | 0.6875 | 0.7447 | 0.6471 | 0.6667 |
| 4 | 30 | 19 | 0.8604 | 0.9158 | 0.8333 | 0.7969 | 0.5938 | 1.0000 | 1.0000 | 0.7451 |

五折最佳 Val AUC 为 **0.8675 ± 0.0419**。下表为五折 Test 均值 ± 样本标准差。[完整 Test 汇总](test_summary.json)

| 指标 | 五折 Test |
| --- | ---: |
| AUC | 0.8448 ± 0.0691 |
| ACC | 0.7738 ± 0.0592 |
| BACC | 0.7667 ± 0.0425 |
| Sensitivity | 0.7250 ± 0.1157 |
| Specificity | 0.8083 ± 0.1604 |
| Precision | 0.7663 ± 0.1778 |
| F1 | 0.7251 ± 0.0428 |

与[首次纯净版](../eupe_abmilx_s123_20261208_170713/test_summary.json)相比，Test AUC 差值为 +0.1388。所有结果来自同一 Seed123 五折，当前归档提供一次训练随机种子的比较。
