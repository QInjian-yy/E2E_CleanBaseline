# 第八组预选 4HR-only，Encoder 学习率 5e-6

本组沿用第七组的 HR 图块、Seed123 五折和训练种子 1，将 Encoder 学习率从 1e-5 调至 5e-6。与第六组对照时，两组的学习率、增强线程数和 HR 缓存一致，区别在于第六组同时输入 LR 像素。 [生效配置与数据哈希](run.json)

## 五折结果

每折训练 50 轮，以最高 Val AUC 选权重。Test AUC 使用连续肿瘤概率，其余分类指标按 argmax 计算。

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15 | 0.9179 | 0.8043 | 0.8077 | 0.7846 | 0.6563 | 0.9130 |
| 1 | 39 | 0.9162 | 0.8341 | 0.8354 | 0.8118 | 0.6875 | 0.9362 |
| 2 | 21 | 0.8015 | 0.9036 | 0.8734 | 0.8438 | 0.6875 | 1.0000 |
| 3 | 28 | 0.8624 | 0.7314 | 0.6962 | 0.6749 | 0.5625 | 0.7872 |
| 4 | 11 | 0.8488 | 0.9164 | 0.8333 | 0.7969 | 0.5938 | 1.0000 |
| 均值 | — | 0.8694 | 0.8380 | 0.8092 | 0.7824 | 0.6375 | 0.9273 |
| 样本标准差 | — | 0.0490 | 0.0758 | 0.0674 | 0.0640 | 0.0568 | 0.0873 |

393 张测试切片中，肿瘤检出 102 张、漏检 58 张，正常切片正确识别 216 张、误报 17 张。第八组与第七组的最佳 Val AUC 均值分别为 0.8694 和 0.8705，Test AUC 分别为 0.8380 和 0.8395。同为 Encoder 学习率 5e-6 的第六组与第八组，Test AUC 分别为 0.8423 和 0.8380，肿瘤召回分别为 0.7188 和 0.6375。以上比较基于同一划分和单一训练种子。 [验证选点](fit_summary.json) · [测试汇总](test_summary.json)

## 模型与训练

官方 EUPE ConvNeXt-Tiny 对每张切片的 `[4N,3,256,256]` HR 图像整批编码。ABMILX 接收 `[1,4N,768]`，输出 `[1,2]`。训练 EUPE 最后一个下采样层、最后一个 Stage 和全部 ABMILX。总参数 28,086,977，可训练参数 15,737,441。每个 Region 的四张 HR 沿用同折 LR 取块器预选的结果，并共享增强参数。Fit、Test 的 LR 读图和像素缓存均为零。

每步一张 WSI，标准交叉熵，AdamW，权重衰减 0.01，MIL 学习率 2e-4。使用 BF16、4 个增强线程、12 GiB FastRAM。最大 Bag 检查覆盖 61 个 Region 和 244 张 HR，完成两次 BF16 参数更新及真实图像推理。 [配置文件](config.yaml) · [运行版本 e861cb6](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/e861cb604b997418c7e01e7a8c8e51cfbfe19a5f)

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_hr_enc5e6_fast_g8_20261213_123619 --config partial_tuning/config_hr_5e6.yaml --device cuda:0 --data-root /data/CAMELYON16
~~~

复跑时使用新的运行名。

## 时间与内存

北京时间 2026 年 12 月 13 日 12:36:19 启动 Screen，17:17:36 写出 Fit 汇总，17:19:22 写出 Test 汇总，含启动前检查共 4 小时 43 分 03 秒。各折第 2–50 轮平均 66.70 秒。Fit 和 Test 均已释放像素缓存。 [Screen 日志](train.log) · [训练资源记录](fit_resources.jsonl) · [测试资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 7.58 GiB | 7.20 GiB |
| PyTorch 已分配显存峰值 | 2.62 GiB | 2.44 GiB |
| PyTorch 预留显存峰值 | 7.26 GiB | 6.89 GiB |
| 进程 CPU 内存峰值（RSS） | 6.24 GiB | 2.33 GiB |
| FastRAM 像素缓存峰值 | 3.91 GiB | 1.05 GiB |

进程显存由驱动在各轮训练与验证结束时、各折测试结束时采样。PyTorch 峰值为轮内分配器统计。
