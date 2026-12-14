# 第十一组 4HR-only，Encoder 学习率 5e-6，训练种子 2

用训练种子 2 复验第八组，并与第十组 LR+4HR 配对。使用 Seed123 五折及逐折预选的同一批四张 HR。 [第八组](../eupe_abmilx_hr_enc5e6_fast_g8_20261213_123619/README.md) · [第十组](../eupe_abmilx_lrhr_enc5e6_fast_g10_seed2_20261214_005743/README.md) · [运行配置与数据哈希](run.json)

## 五折结果

每折训练 50 轮，按最高 Val AUC 选 checkpoint。Test AUC 使用连续肿瘤概率，其他分类指标取 argmax。 [训练汇总](fit_summary.json) · [测试汇总](test_summary.json)

| Fold | 最佳轮 | Val AUC | Test AUC | ACC | BACC | 肿瘤召回 | 特异度 | 精确率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14 | 0.8996 | 0.8122 | 0.8333 | 0.8111 | 0.6875 | 0.9348 | 0.8800 | 0.7719 |
| 1 | 21 | 0.8697 | 0.8737 | 0.7089 | 0.7204 | 0.7813 | 0.6596 | 0.6098 | 0.6849 |
| 2 | 45 | 0.7982 | 0.9388 | 0.8608 | 0.8481 | 0.7813 | 0.9149 | 0.8621 | 0.8197 |
| 3 | 15 | 0.8336 | 0.7793 | 0.7848 | 0.7443 | 0.5313 | 0.9574 | 0.8947 | 0.6667 |
| 4 | 47 | 0.8308 | 0.8668 | 0.8205 | 0.8003 | 0.6875 | 0.9130 | 0.8462 | 0.7586 |
| 均值 | — | 0.8464 | 0.8542 | 0.8017 | 0.7848 | 0.6937 | 0.8759 | 0.8185 | 0.7404 |
| 样本标准差 | — | 0.0391 | 0.0614 | 0.0586 | 0.0518 | 0.1022 | 0.1223 | 0.1181 | 0.0635 |

393 张测试切片中，检出 111 张肿瘤、漏检 49 张、正确识别 204 张正常切片、误报 29 张。相比同 seed 的第十组，Test AUC 提高 0.0208，五折中有 4 折提高。第八组与第十一组相比，Val AUC 从 0.8694 到 0.8464，Test AUC 从 0.8380 到 0.8542。 [周期对照](../README.md)

## 模型和运行设置

官方 EUPE ConvNeXt-Tiny 整批编码每张切片的 `[4N,3,256,256]` HR 图块，ABMILX 接收 `[1,4N,768]`。微调 EUPE 的最后一个下采样层和 Stage，以及 ABMILX。总参数 28,086,977，可训练参数 15,737,441。使用标准交叉熵、AdamW、权重衰减 0.01、MIL 学习率 2e-4、BF16、4 个增强线程和 12 GiB FastRAM。沿用 244 张 HR 的最大切片验证，已核对五折 HR 索引。Fit 和 Test 中 LR 图像缓存均为零。 [配置文件](config.yaml) · [运行版本 d40cc41](https://github.com/QInjian-yy/E2E_CleanBaseline/tree/d40cc413ade490cd638ffafa340ddb5cd2864864)

~~~bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python CUDA_VISIBLE_DEVICES=0
bash partial_tuning/launch_seed2_serial.sh 20261214_005743
~~~

复跑时使用新的队列时间戳。

## 时间与内存

北京时间 2026 年 12 月 14 日 09:36:53 启动 Fit，14:22:31 接续 Test，14:24:18 完成。共 4 小时 47 分 25 秒。各折第 2–50 轮平均 67.47 秒。Fit 和 Test 均已释放图像缓存。 [训练日志](train.log) · [Fit 资源记录](fit_resources.jsonl) · [Test 资源记录](test_resources.jsonl)

| 指标 | Fit | Test |
| --- | ---: | ---: |
| 进程显存采样最高值 | 8.98 GiB | 7.20 GiB |
| PyTorch 已分配显存峰值 | 2.62 GiB | 2.44 GiB |
| PyTorch 预留显存峰值 | 8.66 GiB | 6.89 GiB |
| 进程 CPU 内存峰值（RSS） | 6.24 GiB | 2.33 GiB |
| FastRAM 像素缓存峰值 | 3.91 GiB | 1.05 GiB |

进程显存取各训练轮和各测试折结束时的驱动采样最高值。PyTorch 峰值取轮内分配器统计。
