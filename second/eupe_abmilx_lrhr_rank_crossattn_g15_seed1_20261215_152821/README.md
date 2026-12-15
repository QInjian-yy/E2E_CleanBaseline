# G15 区域内交叉注意力

G15 以 G14 为对照。每个区域的 LR 特征查询同区 4 张 HR 的特征，交叉注意力的输出加回 LR 特征。ABMILX 接收更新后的 LR 特征和原来的 4 个 HR 特征，输入为 `[1, 5N, 768]`，其中 `N` 为切片的区域数。G15 沿用 G14 的旧 ResNet18 Top4 缓存、Seed123 五折和训练折 HR 排序监督。总参数 30,449,345，可训练参数 18,099,809。 [G14 对照](../eupe_abmilx_lrhr_rank_enc5e6_fast_g14_seed1_20261214_211003/README.md) · [实现说明](../../partial_tuning/HR_RANK.md#g15-region-level-cross-attention)

训练种子为 1，每折 50 轮。Encoder 和 MIL 学习率分别为 `5e-6` 和 `2e-4`，交叉注意力使用 MIL 学习率。BF16，按尺度整批编码，4 个增强线程，12 GiB FastRAM。每折以最高 Val AUC 选权重。 [配置与来源](run.json) · [训练日志](train.log)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 38 | 0.9043 | 0.7846 | 0.7308 | 0.7289 | 0.7188 | 0.7391 |
| 1 | 20 | 0.9176 | 0.8541 | 0.7722 | 0.7636 | 0.7188 | 0.8085 |
| 2 | 19 | 0.8278 | 0.8850 | 0.8481 | 0.8275 | 0.7188 | 0.9362 |
| 3 | 37 | 0.8655 | 0.7766 | 0.5949 | 0.6297 | 0.8125 | 0.4468 |
| 4 | 11 | 0.8621 | 0.9572 | 0.8846 | 0.8641 | 0.7500 | 0.9783 |
| 均值 | — | 0.8754 | 0.8515 | 0.7661 | 0.7628 | 0.7438 | 0.7818 |
| 样本标准差 | — | 0.0359 | 0.0748 | 0.1133 | 0.0913 | 0.0407 | 0.2105 |

五折 Test AUC 已用 393 张切片的预测概率逐折复算。相比 G14，Test AUC 下降 0.0098，五折中两折上升、三折下降。肿瘤召回增加 2.50 个百分点，特异度下降 4.61 个百分点。该对照覆盖一个训练种子。 [验证汇总](fit_summary.json) · [测试汇总](test_summary.json)

北京时间 2026 年 12 月 15 日 15:28:21 启动，次日 00:21:27 写出测试汇总，总耗时约 8 小时 53 分。Fit 期间 PyTorch 显存峰值为已分配 3.90 GiB、预留 7.76 GiB，进程 RSS 峰值为 11.25 GiB。 [Fit 资源记录](fit_resources.jsonl) · [Test 资源记录](test_resources.jsonl)

运行提交为 `e67449e38b03fb3dcf0df32f1789e118b88a9056`。复现时用新的运行名。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/.." CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh rank eupe_abmilx_lrhr_rank_crossattn_g15_seed1_20261215_152821 \
  --config partial_tuning/config_lrhr_5e6_cross_attention.yaml \
  --annotations /data/cleanbaseline_hr_rank/lesion_annotations.zip \
  --device cuda:0 --data-root /data/CAMELYON16
```
