# 第五组 LR + 4HR，Encoder 学习率 2.5e-6

第五组把每折训练预算统一为 50 轮，与第四组在相同条件下比较 Encoder 学习率。第四组使用 1e-5，本组使用 2.5e-6。两组的运行版本、划分、HR 缓存索引和其余训练配置一致。[第四组对照](../eupe_abmilx_lrhr_enc1e5_fast_20261211_184928/README.md) · [运行配置与数据哈希](run.json)

## 五折结果

每折按最高 Val AUC 选定权重。表中 ACC、BACC、召回、特异度、精确率和 F1 均来自该权重在外层 Test 上的 argmax 分类结果。AUC 使用连续肿瘤概率。[验证选点](fit_summary.json) · [测试汇总](test_summary.json) · [完整日志](train.log)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 | 精确率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 48 | 0.9119 | 0.8111 | 0.8333 | 0.8064 | 0.6562 | 0.9565 | 0.9130 | 0.7636 |
| 1 | 34 | 0.9109 | 0.8371 | 0.8101 | 0.8055 | 0.7812 | 0.8298 | 0.7576 | 0.7692 |
| 2 | 43 | 0.8198 | 0.8637 | 0.8228 | 0.8062 | 0.7188 | 0.8936 | 0.8214 | 0.7667 |
| 3 | 26 | 0.8370 | 0.7560 | 0.7215 | 0.7161 | 0.6875 | 0.7447 | 0.6471 | 0.6667 |
| 4 | 19 | 0.8604 | 0.9158 | 0.8333 | 0.7969 | 0.5938 | 1.0000 | 1.0000 | 0.7451 |
| 均值 | — | 0.8680 | 0.8367 | 0.8042 | 0.7862 | 0.6875 | 0.8849 | 0.8278 | 0.7423 |
| 样本标准差 | — | 0.0422 | 0.0595 | 0.0472 | 0.0394 | 0.0699 | 0.1014 | 0.1365 | 0.0433 |

五折共评估 393 张切片。160 张肿瘤中检出 110 张、漏检 50 张，233 张正常中正确识别 206 张、误报 27 张。Fold 3 的 Test AUC 最低，Fold 4 的 Test AUC 最高，但 Fold 4 仅检出 19/32 张肿瘤切片。[Fold 3 逐张预测](fold_3/test_predictions.csv) · [Fold 4 逐张预测](fold_4/test_predictions.csv)

相对第四组，本组五折最佳 Val AUC 均值提高 0.0027，Test AUC 均值下降 0.0137，肿瘤召回下降 5.00 个百分点。结论限于同一划分和一个训练种子。[两组汇总](../README.md)

## 模型与训练

官方 EUPE ConvNeXt-Tiny 共享权重，按尺度整批编码 `[N,3,512,512]` 和 `[4N,3,256,256]`，分别得到 `[N,768]`、`[4N,768]`。每张 LR 后接同折预选的四张 HR，官方 ABMILX 接收 `[1,5N,768]` 并输出 `[1,2]`。训练编码器最后一个下采样层、最后一个 Stage 和全部 ABMILX，冻结读出 LayerNorm。总参数 28,086,977，可训练参数 15,737,441。[官方模型、论文与权重来源](../../README.md#固定的官方模型)

CAMELYON16 Seed123 五折，训练种子 1。每步一张 WSI，BF16，标准交叉熵，AdamW，权重衰减 0.01，MIL 学习率 2e-4，学习率固定。训练时同一 Region 的五张图共享翻转、旋转和颜色增强参数。验证和测试使用原图。共享 12 GiB FastRAM，关闭梯度重算。[配置文件](config.yaml) · [训练版本 381709e](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/381709e3a11a3c2ed1c0259c121066024d72809d)

实际启动命令如下，复现时需使用新的运行名。

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON="$HOME/miniconda3/envs/wsi/bin/python"
bash launch_fast.sh partial eupe_abmilx_lrhr_enc2p5e6_fast_g5_20261212_073045 --config partial_tuning/config_lrhr_2p5e6.yaml --device cuda:0 --data-root /data/CAMELYON16
~~~

## 时间与内存

北京时间 2026 年 12 月 12 日 07:30:45 启动，20:09:11 完成 Fit，20:13:53 写出 Test 汇总。各折第 2–50 轮平均耗时 179.52 秒。Fit 和 Test 退出时共享像素缓存均已清空。[训练资源记录](fit_resources.jsonl) · [测试资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 7.97 GiB | 7.26 GiB |
| PyTorch 已分配显存峰值 | 3.87 GiB | 2.69 GiB |
| PyTorch 预留显存峰值 | 7.64 GiB | 6.96 GiB |
| 进程 CPU 内存峰值（RSS） | 14.19 GiB | 8.38 GiB |
| FastRAM 像素缓存峰值 | 8.70 GiB | 5.65 GiB |

进程显存由驱动在各轮训练与验证结束时、各折测试结束时采样。PyTorch 峰值由分配器在轮内统计。[逐轮样例](fold_4/epochs.jsonl) · [资源统计实现](../../training_support/performance.py)
