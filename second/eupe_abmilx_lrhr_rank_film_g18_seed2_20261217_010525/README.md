# G18 LR 引导 HR 特征的 FiLM

G18 与 G17 配对，检验每个低倍 Region 的 LR 特征能否帮助模型解释同区四张 HR。新增的 FiLM 模块由 LR 产生逐通道缩放与偏移，调整四个对应 HR 特征。LR 特征原样保留，ABMILX 仍接收 `[1,5N,768]`。该模块增加 149,056 个可训练参数，使用 MIL 学习率，初始化时输出与 G17 相同。 [设计依据与实现](../../partial_tuning/G18.md)

G17 和 G18 的配置只在 `region_film: true` 上不同。两组同为训练种子 2、旧 ResNet18 Top4 HR 缓存、Seed123 五折、Train XML 排序监督、50 轮、BF16、4 个增强线程和 12 GiB FastRAM。数据、缓存、官方模型和运行环境记录一致。每折以最高 Val AUC 选权重。 [配置与来源](run.json) · [G17 对照](../eupe_abmilx_lrhr_rank_enc5e6_fast_g17_seed2_20261216_162321/README.md)

| Fold | 最佳轮 | Val AUC | G17 Test AUC | G18 Test AUC | ACC | BACC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 41 | 0.9172 | 0.7962 | 0.8444 | 0.8077 | 0.7942 | 0.7188 | 0.8696 |
| 1 | 15 | 0.9056 | 0.7995 | 0.8551 | 0.7975 | 0.7749 | 0.6562 | 0.8936 |
| 2 | 16 | 0.8225 | 0.9016 | 0.9036 | 0.8608 | 0.8381 | 0.7188 | 0.9574 |
| 3 | 13 | 0.8077 | 0.7035 | 0.7527 | 0.7342 | 0.7317 | 0.7188 | 0.7447 |
| 4 | 29 | 0.8043 | 0.9127 | 0.8787 | 0.8333 | 0.8064 | 0.6562 | 0.9565 |
| 均值 | — | 0.8515 | 0.8227 | 0.8469 | 0.8067 | 0.7891 | 0.6938 | 0.8844 |
| 样本标准差 | — | 0.0553 | 0.0863 | 0.0574 | 0.0474 | 0.0394 | 0.0342 | 0.0871 |

五折 Test AUC 已从 393 张切片预测概率复算，测试切片与 G17 逐折一致。相对 G17，G18 的 Test AUC 均值增加 0.0242，五折中四折提高。肿瘤召回增加 8.13 个百分点，特异度下降 6.00 个百分点。最佳 Val AUC 均值下降 0.0071，只有前 3 折有所提升。该配对只覆盖一个训练种子。 [Fit 汇总](fit_summary.json) · [Test 汇总](test_summary.json)

总参数 28,236,033，可训练 15,886,497。训练期间 PyTorch 已分配显存峰值为 3.87 GiB，预留峰值 9.10 GiB，进程 RSS 峰值 11.36 GiB。北京时间 2026 年 12 月 17 日 01:05:25 启动，09:51:00 正常退出，约 8 小时 46 分。运行提交为 `ea726a13e93f5921448eb855e38eed900f454b73`。 [日志](train.log) · [训练资源](fit_resources.jsonl) · [测试资源](test_resources.jsonl)

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry"
export CUDA_VISIBLE_DEVICES=0
/home/ubuntu/miniconda3/envs/wsi/bin/python -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank fit \
  --run eupe_abmilx_lrhr_rank_film_g18_seed2_20261217_010525 --config partial_tuning/config_g18.yaml \
  --annotations /data/cleanbaseline_hr_rank/lesion_annotations.zip \
  --device cuda:0 --data-root /data/CAMELYON16
/home/ubuntu/miniconda3/envs/wsi/bin/python -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank test \
  --run eupe_abmilx_lrhr_rank_film_g18_seed2_20261217_010525
```
