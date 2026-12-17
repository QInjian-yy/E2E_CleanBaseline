# G17 LR + 4HR 排序监督，训练种子 2

G17 使用 G10 的 LR + 4HR、旧 ResNet18 Top4 缓存、Seed123 五折及训练种子 2，在训练折加入 G14 的 HR 排序损失。每折训练 50 轮，按最高验证 AUC 选择权重，再评估 Test。配置、缓存哈希、数据来源、官方模型版本和运行环境已记录在 [run.json](run.json)。 [实验方案](../../partial_tuning/HR_RANK.md#g17-种子-2-的-lr--4hr-排序监督复验)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 23 | 0.9019 | 0.7962 | 0.8205 | 0.7860 | 0.5938 | 0.9783 |
| 1 | 32 | 0.9029 | 0.7995 | 0.8481 | 0.8225 | 0.6875 | 0.9574 |
| 2 | 18 | 0.8211 | 0.9016 | 0.8861 | 0.8594 | 0.7188 | 1.0000 |
| 3 | 28 | 0.8533 | 0.7035 | 0.6962 | 0.6649 | 0.5000 | 0.8298 |
| 4 | 37 | 0.8139 | 0.9127 | 0.7949 | 0.7595 | 0.5625 | 0.9565 |
| 均值 | — | 0.8586 | 0.8227 | 0.8092 | 0.7785 | 0.6125 | 0.9444 |
| 样本标准差 | — | 0.0426 | 0.0863 | 0.0716 | 0.0738 | 0.0900 | 0.0665 |

五折 Test AUC 已根据 393 张切片的预测概率复算。与相同种子、相同 HR 缓存的 G10 相比，G17 的 Test AUC 为 0.8227，G10 为 0.8333。G17 的最佳 Val AUC 均值为 0.8586，G10 为 0.8506。这次复验覆盖训练种子 2。 [G10 对照](../eupe_abmilx_lrhr_enc5e6_fast_g10_seed2_20261214_005743/README.md) · [Fit 汇总](fit_summary.json) · [Test 汇总](test_summary.json)

模型使用官方 EUPE ConvNeXt-Tiny 与 ABMILX。每个 Region 编码一张 LR 与四张 HR，ABMILX 输入为 `[1,5N,768]`。训练损失为切片交叉熵加 0.1 倍 HR 排序损失，排序标签只来自本折 Train XML。Encoder 学习率为 `5e-6`，MIL 为 `2e-4`，BF16，4 个增强线程，FastRAM 12 GiB。总参数 28,086,977，可训练 15,737,441。 [实际配置](config.yaml) · [损失定义](../../partial_tuning/HR_RANK.md)

北京时间 2026 年 12 月 16 日 16:23:22 启动，12 月 17 日 01:05:20 写出 Test 汇总，约 8 小时 42 分。训练期间 PyTorch 已分配显存峰值为 3.87 GiB，预留峰值 9.10 GiB，进程 RSS 峰值 11.35 GiB。运行提交为 `a231ca3393770f5f3918e8d44df1648219f4a48d`。 [日志](train.log) · [训练资源](fit_resources.jsonl) · [测试资源](test_resources.jsonl)

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry"
export CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh rank eupe_abmilx_lrhr_rank_enc5e6_fast_g17_seed2_20261216_162321 \
  --config partial_tuning/config_lrhr_5e6_seed2.yaml \
  --annotations /data/cleanbaseline_hr_rank/lesion_annotations.zip \
  --device cuda:0 --data-root /data/CAMELYON16
```
