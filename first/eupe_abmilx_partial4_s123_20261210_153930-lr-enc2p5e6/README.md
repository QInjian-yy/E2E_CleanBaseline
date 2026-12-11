# 部分微调，LR-only，Encoder LR 2.5e-6

本组评估整批 LR 输入下的 Encoder 学习率。与另一组 LR-only 相比，配置差异为 Encoder 学习率。首次纯净版还使用了全骨干微调和每四张 LR Region 编码，适合作为历史参照。

LR `[N,3,512,512] → [N,768] → [1,N,768] → [1,2]`。每张 WSI 的全部 Region 由官方 EUPE 一次编码，再交给官方 ABMILX。

仅微调 EUPE 的最后一个 Stage 和对应下采样层，冻结原生读出 LayerNorm，训练 ABMILX 全部参数。总参数 28,086,977，可训练参数 15,737,441。WSI batch size 为 1，Encoder 整批前向，梯度检查点开启。BF16、普通交叉熵、AdamW（weight decay `0.01`）、Head LR `2e-4`，Seed123 五折和训练 seed `1`。训练沿用原图像增强，Val/Test 关闭随机增强。每折用最高 Val AUC 选择权重，AUC 使用连续肿瘤类概率，其余指标使用 logits 的 argmax（对应固定 0.5 阈值）。

北京时间 2026-12-10 15:39:30 启动，2026-12-10 22:31:47 写入最后一轮训练记录，拟合历时约 6 小时 52 分钟。Test 汇总写入时间为 2026-12-11 17:01:30。运行环境为 RTX 3090，归档记录中没有本组独立的显存峰值测量。

运行代码提交为 `b20023a3899782c325b8b61b1440f7a1d361478b`。[初始配置](config.yaml) · [运行环境和数据哈希](run.json) · [训练日志](train.log) · [测试日志](test.log) · [官方模型来源](../../README.md#固定的官方模型)

五折均训练 50 轮。完成三组训练后，接续脚本统一串行调用相同的 Test 入口。

以下命令对应本次运行的 Fit 和 Test 入口。实际 Test 由接续脚本调用。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
PYTHON="$HOME/miniconda3/envs/wsi/bin/python"
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train fit \
  --run eupe_abmilx_partial4_s123_20261210_153930-lr-enc2p5e6 --config partial_tuning/config_lr_2p5e6.yaml \
  --device cuda:0 --data-root /data/CAMELYON16
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train test \
  --run eupe_abmilx_partial4_s123_20261210_153930-lr-enc2p5e6 --device cuda:0 --data-root /data/CAMELYON16
```

| Fold | 实跑轮数 | 最佳轮 | Val AUC | Test AUC | Test ACC | Test BACC | Test Sensitivity | Test Specificity | Test Precision | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50 | 31 | 0.7547 | 0.6189 | 0.5769 | 0.5842 | 0.6250 | 0.5435 | 0.4878 | 0.5479 |
| 1 | 50 | 27 | 0.7141 | 0.6283 | 0.5063 | 0.5402 | 0.7188 | 0.3617 | 0.4340 | 0.5412 |
| 2 | 50 | 12 | 0.6586 | 0.6636 | 0.7468 | 0.6875 | 0.3750 | 1.0000 | 1.0000 | 0.5455 |
| 3 | 50 | 1 | 0.6471 | 0.5000 | 0.5570 | 0.4830 | 0.0938 | 0.8723 | 0.3333 | 0.1463 |
| 4 | 50 | 1 | 0.6294 | 0.6444 | 0.5897 | 0.5000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

五折最佳 Val AUC 为 **0.6808 ± 0.0520**。下表为五折 Test 均值 ± 样本标准差。[完整 Test 汇总](test_summary.json)

| 指标 | 五折 Test |
| --- | ---: |
| AUC | 0.6110 ± 0.0643 |
| ACC | 0.5954 ± 0.0904 |
| BACC | 0.5590 ± 0.0818 |
| Sensitivity | 0.3625 ± 0.3161 |
| Specificity | 0.7555 ± 0.2886 |
| Precision | 0.4510 ± 0.3607 |
| F1 | 0.3562 ± 0.2635 |

与[首次纯净版](../eupe_abmilx_s123_20261208_170713/test_summary.json)相比，Test AUC 差值为 -0.0950。所有结果来自同一 Seed123 五折，当前归档提供一次训练随机种子的比较。
