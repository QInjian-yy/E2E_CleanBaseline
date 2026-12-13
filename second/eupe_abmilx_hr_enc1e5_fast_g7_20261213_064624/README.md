# 第七组预选 4HR-only，Encoder 学习率 1e-5

第七组评估第四组中 LR 直接输入分类网络的贡献。两组采用相同的 CAMELYON16 Seed123 五折划分、Encoder 学习率和逐折四图块 HR 缓存。第七组分类器只读 HR 像素，保留 LR 选择器先前选出的四张 HR。所有 Fit 和 Test 记录的 LR 读取与缓存占用均为零。[第四组对照](../eupe_abmilx_lrhr_enc1e5_fast_20261211_184928/README.md) [运行配置与数据哈希](run.json)

## 五折结果

每折以最高 Val AUC 选权重。Test AUC 使用连续肿瘤概率，其余分类指标按 argmax 计算。[验证选点](fit_summary.json) · [测试汇总](test_summary.json) · [完整日志](train.log)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 | 精确率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13 | 0.9215 | 0.8200 | 0.8205 | 0.7955 | 0.6562 | 0.9348 | 0.8750 | 0.7500 |
| 1 | 30 | 0.9029 | 0.8298 | 0.8481 | 0.8175 | 0.6562 | 0.9787 | 0.9545 | 0.7778 |
| 2 | 14 | 0.7965 | 0.9043 | 0.8861 | 0.8594 | 0.7188 | 1.0000 | 1.0000 | 0.8364 |
| 3 | 28 | 0.8838 | 0.7291 | 0.7215 | 0.7061 | 0.6250 | 0.7872 | 0.6667 | 0.6452 |
| 4 | 11 | 0.8478 | 0.9144 | 0.8333 | 0.8016 | 0.6250 | 0.9783 | 0.9524 | 0.7547 |
| 均值 | — | 0.8705 | 0.8395 | 0.8219 | 0.7960 | 0.6562 | 0.9358 | 0.8897 | 0.7528 |
| 样本标准差 | — | 0.0495 | 0.0750 | 0.0613 | 0.0561 | 0.0383 | 0.0864 | 0.1325 | 0.0693 |

五折共评估 393 张切片。160 张肿瘤中检出 105 张、漏检 55 张，233 张正常中正确识别 218 张、误报 15 张。

相对第四组，最佳 Val AUC 均值从 0.8653 到 0.8705，Test AUC 从 0.8504 到 0.8395。Fold 0、1 的 Test AUC 上升，其余三折下降。肿瘤漏检从 42 张到 55 张，正常切片误报从 33 张到 15 张。结果说明预选 HR 保留了较多判别信息，引入 LR 时观察到更高的肿瘤召回。第四组用串行增强，第七组用 4 线程。结论限于该选择器、划分和一个训练种子。[并行增强验证](../../docs/FASTRAM_TRAINING.md#gpu-3090-并行增强实测2026-12-12)

## 模型与训练

EUPE 整批编码一张切片的 `[4N,3,256,256]` HR 图像，按 Region 和原 HR 顺序输出 `[4N,768]`，ABMILX 接收 `[1,4N,768]` 并输出 `[1,2]`。 官方 EUPE ConvNeXt-Tiny 与 ABMILX，训练编码器最后一个下采样层、最后一个 Stage 和全部 ABMILX，冻结读出 LayerNorm。总参数 28,086,977，可训练参数 15,737,441。[官方模型与权重](../../README.md#固定的官方模型)

训练种子 1，五折各 50 轮，每步一张 WSI。BF16，标准交叉熵，AdamW，权重衰减 0.01，MIL 学习率 2e-4。4 个增强线程，12 GiB FastRAM，关闭梯度重算。验证和测试使用原图。 每个 Region 的四张 HR 共享增强参数。RTX 3090 上已通过最大 Bag 的 BF16 验证，61 个 Region 对应 244 张 HR，完成两次参数更新和真实图像推理。 [配置文件](config.yaml) · [训练版本 18d9b12](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/18d9b128842947bde028621d9fc7ec7818316b0f)

实际使用以下训练命令。复现时使用新的运行名。

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_hr_enc1e5_fast_g7_20261213_064624 --config partial_tuning/config_hr_1e5.yaml --device cuda:0 --data-root /data/CAMELYON16
~~~

## 时间与内存

北京时间 2026 年 12 月 13 日 06:46:24 启动 Screen，11:30:03 完成 Fit，11:31:50 写出 Test 汇总。含启动前 GPU 检查的总用时为 4 小时 45 分 26 秒。 各折第 2–50 轮平均 66.93 秒。Fit 和 Test 退出时像素缓存均已清空。 [训练资源记录](fit_resources.jsonl) · [测试资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 7.58 GiB | 7.20 GiB |
| PyTorch 已分配显存峰值 | 2.62 GiB | 2.44 GiB |
| PyTorch 预留显存峰值 | 7.26 GiB | 6.89 GiB |
| 进程 CPU 内存峰值（RSS） | 6.21 GiB | 2.33 GiB |
| FastRAM 像素缓存峰值 | 3.91 GiB | 1.05 GiB |

进程显存由驱动在各轮训练与验证结束时、各折测试结束时采样。PyTorch 峰值来自轮内分配器统计。
