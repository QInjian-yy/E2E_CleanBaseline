# G19 新 EUPE Top6 缓存对照

沿用 [G16](../eupe_abmilx_lrhr_enc5e6_eupe_top4_g16_seed1_20261216_010216/README.md) 与 [G6](../eupe_abmilx_lrhr_enc5e6_fast_g6_20261212_221248/README.md) 的 `LR + HR`、Seed123 五折划分、训练种子 1、每折 50 轮、部分微调（`downsample_layers.3`、`stages.3`）与学习率配置（Encoder LR `5e-6`，MIL LR `2e-4`，weight decay `0.01`，`bf16`）。与 G16 相比，本组仅将每 Region 的 HR 数量从 4 增至 6，并切换为对应的 EUPE Top6 缓存（`eupe_hr_crops_20261215_104307/fold_<k>_top6`）。两组的数据哈希、运行环境、官方模型及权重记录一致。每折按最高 Val AUC 选点。G19 运行提交为 `f9a71e7985d643f4793c267f39d20b59f5ddfaee`。 [配置与缓存哈希](run.json)

| Fold | 最佳轮 | Val AUC | G6 Test AUC | G16 Test AUC | G19 Test AUC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15 | 0.8926 | 0.8213 | 0.8336 | 0.8149 | 0.5000 | 0.9783 |
| 1 | 29 | 0.8903 | 0.8072 | 0.7766 | 0.8324 | 0.5938 | 0.8511 |
| 2 | 43 | 0.8172 | 0.8783 | 0.8105 | 0.9302 | 0.8125 | 0.9362 |
| 3 | 46 | 0.8804 | 0.7666 | 0.7640 | 0.7394 | 0.5625 | 0.7447 |
| 4 | 21 | 0.8488 | 0.9382 | 0.8288 | 0.8910 | 0.8125 | 0.6957 |
| 均值 | — | 0.8659 | 0.8423 | 0.8027 | 0.8416 | 0.6562 | 0.8412 |

G19 最佳 Val AUC 为 `0.8659 ± 0.0324`（较 G16 高 `0.0169`），Test AUC 为 `0.8416 ± 0.0734`（较 G16 高 `0.0389`，基本追平 G6 的 `0.8423`）。Test ACC 为 `0.7659 ± 0.0784`，BACC 为 `0.7487 ± 0.0801`，F1 为 `0.6927 ± 0.1024`。用 393 张切片的预测概率复算了逐折 Test AUC，测试切片与 G6、G16 逐折一致。G19 检出 `105/160` 张肿瘤切片（漏检 55 张），正确识别 `196/233` 张正常切片（误报 37 张）；相比 G16 少漏检 2 张、少误报 7 张，但相比 G6 仍多漏检 10 张、多误报 15 张。该对照仅覆盖训练种子 1，且各折第 2–50 轮平均耗时 `153.18` 秒、显存进程峰值 `12.62 GiB`、RSS 峰值 `13.55 GiB`。[训练汇总](fit_summary.json) · [测试汇总](test_summary.json)

北京时间 2026 年 12 月 17 日 10:55:58 启动，21:51:06 写出测试汇总，共约 10 小时 55 分。[训练日志](train.log) · [训练资源](fit_resources.jsonl) · [测试资源](test_resources.jsonl)

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/.." CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_lrhr_enc5e6_eupe_top6_g19_seed1_20261217_105558 \
  --config partial_tuning/config_lrhr_5e6_eupe_top6.yaml --device cuda:0 --data-root /data/CAMELYON16
```
