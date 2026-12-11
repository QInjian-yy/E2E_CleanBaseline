# 部分微调，LR-only，Encoder LR 1e-5

本组评估整批 LR 输入下的 Encoder 学习率。与另一组 LR-only 相比，配置差异为 Encoder 学习率。首次纯净版还使用了全骨干微调和每四张 LR Region 编码，适合作为历史参照。

LR `[N,3,512,512] → [N,768] → [1,N,768] → [1,2]`。每张 WSI 的全部 Region 由官方 EUPE 一次编码，再交给官方 ABMILX。

仅微调 EUPE 的最后一个 Stage 和对应下采样层，冻结原生读出 LayerNorm，训练 ABMILX 全部参数。总参数 28,086,977，可训练参数 15,737,441。WSI batch size 为 1，Encoder 整批前向，梯度检查点开启。BF16、普通交叉熵、AdamW（weight decay `0.01`）、Head LR `2e-4`，Seed123 五折和训练 seed `1`。训练沿用原图像增强，Val/Test 关闭随机增强。每折用最高 Val AUC 选择权重，AUC 使用连续肿瘤类概率，其余指标使用 logits 的 argmax（对应固定 0.5 阈值）。

北京时间 2026-12-10 22:31:48 启动，2026-12-11 05:30:55 写入最后一轮训练记录，拟合历时约 6 小时 59 分钟。Test 汇总写入时间为 2026-12-11 17:02:18。运行环境为 RTX 3090，归档记录中没有本组独立的显存峰值测量。

运行代码提交为 `b20023a3899782c325b8b61b1440f7a1d361478b`。[初始配置](config.yaml) · [运行环境和数据哈希](run.json) · [训练日志](train.log) · [测试日志](test.log) · [官方模型来源](../../README.md#固定的官方模型)

五折均训练 50 轮。完成三组训练后，接续脚本统一串行调用相同的 Test 入口。

以下命令对应本次运行的 Fit 和 Test 入口。实际 Test 由接续脚本调用。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
PYTHON="$HOME/miniconda3/envs/wsi/bin/python"
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train fit \
  --run eupe_abmilx_partial4_s123_20261210_153930-lr-enc1e5 --config partial_tuning/config_lr_1e5.yaml \
  --device cuda:0 --data-root /data/CAMELYON16
"$PYTHON" -B -u -m E2E_CleanBaseline.partial_tuning.train test \
  --run eupe_abmilx_partial4_s123_20261210_153930-lr-enc1e5 --device cuda:0 --data-root /data/CAMELYON16
```

| Fold | 实跑轮数 | 最佳轮 | Val AUC | Test AUC | Test ACC | Test BACC | Test Sensitivity | Test Specificity | Test Precision | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50 | 23 | 0.7813 | 0.7412 | 0.7436 | 0.7160 | 0.5625 | 0.8696 | 0.7500 | 0.6429 |
| 1 | 50 | 29 | 0.7746 | 0.6782 | 0.6456 | 0.6223 | 0.5000 | 0.7447 | 0.5714 | 0.5333 |
| 2 | 50 | 12 | 0.6868 | 0.6915 | 0.7342 | 0.6769 | 0.3750 | 0.9787 | 0.9231 | 0.5333 |
| 3 | 50 | 1 | 0.6182 | 0.4943 | 0.5443 | 0.4674 | 0.0625 | 0.8723 | 0.2500 | 0.1000 |
| 4 | 50 | 32 | 0.7140 | 0.6359 | 0.5769 | 0.5795 | 0.5938 | 0.5652 | 0.4872 | 0.5352 |

五折最佳 Val AUC 为 **0.7150 ± 0.0673**。下表为五折 Test 均值 ± 样本标准差。[完整 Test 汇总](test_summary.json)

| 指标 | 五折 Test |
| --- | ---: |
| AUC | 0.6482 ± 0.0939 |
| ACC | 0.6489 ± 0.0900 |
| BACC | 0.6124 ± 0.0963 |
| Sensitivity | 0.4188 ± 0.2161 |
| Specificity | 0.8061 ± 0.1581 |
| Precision | 0.5963 ± 0.2563 |
| F1 | 0.4689 ± 0.2116 |

与[首次纯净版](../eupe_abmilx_s123_20261208_170713/test_summary.json)相比，Test AUC 差值为 -0.0578。所有结果来自同一 Seed123 五折，当前归档提供一次训练随机种子的比较。
