# 第六组 LR + 4HR，Encoder 学习率 5e-6

第六组在第四组的 1e-5 和第五组的 2.5e-6 之间测试 Encoder 学习率 5e-6，使用相同的 CAMELYON16 Seed123 五折划分和逐折 HR 缓存。增强线程从串行改为 4 线程。第五组配置在完整 Fold 0 复跑前两轮时，串行与 4 线程的损失和验证指标逐项一致。[并行增强验证](../../docs/FASTRAM_TRAINING.md#gpu-3090-并行增强实测2026-12-12) [运行配置与数据哈希](run.json)

## 五折结果

每折以最高 Val AUC 选权重。Test AUC 使用连续肿瘤概率，其余分类指标按 argmax 计算。[验证选点](fit_summary.json) · [测试汇总](test_summary.json) · [完整日志](train.log)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 | 精确率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 0.8949 | 0.8213 | 0.8462 | 0.8173 | 0.6562 | 0.9783 | 0.9545 | 0.7778 |
| 1 | 22 | 0.8953 | 0.8072 | 0.8228 | 0.7912 | 0.6250 | 0.9574 | 0.9091 | 0.7407 |
| 2 | 18 | 0.8052 | 0.8783 | 0.8734 | 0.8487 | 0.7188 | 0.9787 | 0.9583 | 0.8214 |
| 3 | 30 | 0.8719 | 0.7666 | 0.7722 | 0.7586 | 0.6875 | 0.8298 | 0.7333 | 0.7097 |
| 4 | 44 | 0.8692 | 0.9382 | 0.8333 | 0.8444 | 0.9062 | 0.7826 | 0.7436 | 0.8169 |
| 均值 | — | 0.8673 | 0.8423 | 0.8296 | 0.8121 | 0.7188 | 0.9054 | 0.8598 | 0.7733 |
| 样本标准差 | — | 0.0368 | 0.0669 | 0.0373 | 0.0378 | 0.1105 | 0.0925 | 0.1125 | 0.0483 |

五折共评估 393 张切片。160 张肿瘤中检出 115 张、漏检 45 张，233 张正常中正确识别 211 张、误报 22 张。

相对第五组，最佳 Val AUC 均值从 0.8680 到 0.8673，Test AUC 从 0.8367 到 0.8423，Test BACC 从 0.7862 到 0.8121，肿瘤召回提高 3.13 个百分点。总用时节省约 4 小时 10 分钟。这组对照同时涉及 Encoder 学习率和数据增强线程，五折使用一个训练种子。[第五组对照](../eupe_abmilx_lrhr_enc2p5e6_fast_g5_20261212_073045/README.md)

## 模型与训练

同一 EUPE 按尺度整批编码 `[N,3,512,512]` 和 `[4N,3,256,256]`，得到 `[N,768]` 和 `[4N,768]`。每张 LR 后接四张对应 HR，ABMILX 输入 `[1,5N,768]`，输出 `[1,2]`。 官方 EUPE ConvNeXt-Tiny 与 ABMILX，训练编码器最后一个下采样层、最后一个 Stage 和全部 ABMILX，冻结读出 LayerNorm。总参数 28,086,977，可训练参数 15,737,441。[官方模型与权重](../../README.md#固定的官方模型)

训练种子 1，五折各 50 轮，每步一张 WSI。BF16，标准交叉熵，AdamW，权重衰减 0.01，MIL 学习率 2e-4。4 个增强线程，12 GiB FastRAM，关闭梯度重算。验证和测试使用原图。 每个 Region 的 LR 和四张 HR 共享增强参数。 [配置文件](config.yaml) · [训练版本 13b01d3](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/13b01d3adbcbc50b84cba7982b156b126a4ba67a)

实际使用以下训练命令。复现时使用新的运行名。

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_lrhr_enc5e6_fast_g6_20261212_221248 --config partial_tuning/config_lrhr_5e6.yaml --device cuda:0 --data-root /data/CAMELYON16
~~~

## 时间与内存

北京时间 2026 年 12 月 12 日 22:12:48 启动，12 月 13 日 06:42:57 完成 Fit，06:46:19 写出 Test 汇总。总用时为 8 小时 33 分 31 秒。 各折第 2–50 轮平均 121.09 秒。Fit 和 Test 退出时像素缓存均已清空。 [训练资源记录](fit_resources.jsonl) · [测试资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 7.97 GiB | 7.26 GiB |
| PyTorch 已分配显存峰值 | 3.87 GiB | 2.69 GiB |
| PyTorch 预留显存峰值 | 7.64 GiB | 6.96 GiB |
| 进程 CPU 内存峰值（RSS） | 11.14 GiB | 6.96 GiB |
| FastRAM 像素缓存峰值 | 8.70 GiB | 5.65 GiB |

进程显存由驱动在各轮训练与验证结束时、各折测试结束时采样。PyTorch 峰值来自轮内分配器统计。
