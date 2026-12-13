# 第九组预选 4HR-only，Encoder 学习率 2.5e-6

第九组使用 Seed123 五折、训练种子 1 以及与第七、八组相同的预选 HR。相比第八组，Encoder 学习率从 5e-6 降到 2.5e-6。 [生效配置与数据哈希](run.json)

## 五折结果

每折训练 50 轮，以最高 Val AUC 选权重。Test AUC 使用连续肿瘤概率，其余分类指标按 argmax 计算。

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 31 | 0.9159 | 0.8244 | 0.8205 | 0.7955 | 0.6563 | 0.9348 |
| 1 | 47 | 0.9182 | 0.8464 | 0.8228 | 0.7912 | 0.6250 | 0.9574 |
| 2 | 29 | 0.8108 | 0.8976 | 0.7595 | 0.7729 | 0.8438 | 0.7021 |
| 3 | 44 | 0.8675 | 0.7327 | 0.6582 | 0.6729 | 0.7500 | 0.5957 |
| 4 | 13 | 0.8400 | 0.9477 | 0.8846 | 0.8784 | 0.8438 | 0.9130 |
| 均值 | — | 0.8705 | 0.8498 | 0.7891 | 0.7822 | 0.7438 | 0.8206 |
| 样本标准差 | — | 0.0470 | 0.0810 | 0.0855 | 0.0734 | 0.1022 | 0.1619 |

393 张测试切片中，肿瘤检出 119 张、漏检 41 张，正常切片正确识别 191 张、误报 42 张。第七至第九组的最佳 Val AUC 均值分别为 0.8705、0.8694 和 0.8705。第九组的 Test AUC 和肿瘤召回较高，同时误报较多。以上比较基于同一划分与单个训练种子。 [验证选点](fit_summary.json) · [测试汇总](test_summary.json) · [周期对照](../README.md)

## 模型与训练

官方 EUPE ConvNeXt-Tiny 整批编码每张切片的 `[4N,3,256,256]` HR 图像，ABMILX 接收 `[1,4N,768]` 并输出 `[1,2]`。微调 EUPE 最后一个下采样层、最后一个 Stage 和全部 ABMILX。总参数 28,086,977，可训练参数 15,737,441。每个 Region 的四张 HR 由同折 LR 取块器预选，并共享增强参数。Fit 与 Test 的 LR 读图和像素缓存均为零。

训练使用标准交叉熵、AdamW、权重衰减 0.01、MIL 学习率 2e-4、BF16、4 个增强线程和 12 GiB FastRAM。沿用第八组的 244 张 HR 最大切片验证，已核对五折 HR 索引哈希。 [配置文件](config.yaml) · [运行版本 4cb6bc8](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/4cb6bc87529ed50d9c72e439ef3f7db09d3b97de)

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_hr_enc2p5e6_fast_g9_20261213_193307 --config partial_tuning/config_hr_2p5e6.yaml --device cuda:0 --data-root /data/CAMELYON16
~~~

复跑时使用新的运行名。

## 时间与内存

北京时间 2026 年 12 月 13 日 19:33:07 启动，12 月 14 日 00:17:28 写出 Fit 汇总，00:19:14 写出 Test 汇总，共 4 小时 46 分 07 秒。各折第 2–50 轮平均 67.53 秒。Fit 和 Test 结束时像素缓存均已清空。 [Screen 日志](train.log) · [Fit 资源记录](fit_resources.jsonl) · [Test 资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 7.58 GiB | 7.20 GiB |
| PyTorch 已分配显存峰值 | 2.62 GiB | 2.44 GiB |
| PyTorch 预留显存峰值 | 7.26 GiB | 6.89 GiB |
| 进程 CPU 内存峰值（RSS） | 6.24 GiB | 2.34 GiB |
| FastRAM 像素缓存峰值 | 3.91 GiB | 1.05 GiB |

进程显存由驱动在各轮训练与验证结束时、各折测试结束时采样。PyTorch 峰值为轮内分配器统计。
