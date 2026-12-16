# G16 新 EUPE Top4 缓存对照

沿用 G6 的 LR + 4HR、Seed123 五折划分、训练种子 1、每折 50 轮和 Encoder 学习率 `5e-6`。生效配置只有五折 HR 缓存路径不同。两组的数据哈希、运行环境、官方模型及权重记录一致。每折按最高 Val AUC 选点。G16 运行提交为 `f320de859d7c4961436e137589ae4b38b8f89ffb`。 [G6 对照](../eupe_abmilx_lrhr_enc5e6_fast_g6_20261212_221248/README.md) · [配置与缓存哈希](run.json)

| Fold | 最佳轮 | Val AUC | G6 Test AUC | G16 Test AUC | AUC 变化 | 肿瘤召回 | 特异度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 39 | 0.8687 | 0.8213 | 0.8336 | +0.0122 | 0.7188 | 0.8478 |
| 1 | 40 | 0.8610 | 0.8072 | 0.7766 | −0.0306 | 0.7188 | 0.6596 |
| 2 | 8 | 0.8241 | 0.8783 | 0.8105 | −0.0678 | 0.7188 | 0.7872 |
| 3 | 30 | 0.8832 | 0.7666 | 0.7640 | −0.0027 | 0.5312 | 0.8511 |
| 4 | 34 | 0.8077 | 0.9382 | 0.8288 | −0.1094 | 0.5312 | 0.9130 |
| 均值 | — | 0.8490 | 0.8423 | 0.8027 | −0.0396 | 0.6438 | 0.8117 |

G16 Test AUC 的五折样本标准差为 0.0311。Test ACC 为 0.7432 ± 0.0422，BACC 为 0.7277 ± 0.0406。用 393 张切片的预测概率复算了逐折 Test AUC，测试切片与 G6 逐折一致。G16 检出 103/160 张肿瘤切片，正确识别 189/233 张正常切片，相比 G6 多漏检 12 张、多误报 22 张。该对照覆盖一个训练种子。 [训练汇总](fit_summary.json) · [测试汇总](test_summary.json)

下一步先在每折 Train 的同一批有有效 XML 的病灶区域上，成对比较旧 ResNet18 Top4、新 EUPE Top4 和新 EUPE Top6 的病灶命中率与不同病灶覆盖量。重点核对第 5、6 张是否覆盖前 4 张遗漏的病灶，再决定是否投入一次 Top6 五折训练。本组的切片指标无法定位下降来自哪些取块。

北京时间 2026 年 12 月 16 日 01:02:16 启动，09:36:49 写出测试汇总，共约 8 小时 35 分。 [训练日志](train.log) · [训练资源](fit_resources.jsonl) · [测试资源](test_resources.jsonl)

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON=/home/ubuntu/miniconda3/envs/wsi/bin/python
export PYTHONPATH="$PWD/.." CUDA_VISIBLE_DEVICES=0
bash launch_fast.sh partial eupe_abmilx_lrhr_enc5e6_eupe_top4_g16_seed1_20261216_010216 \
  --config partial_tuning/config_lrhr_5e6_eupe_top4.yaml --device cuda:0 --data-root /data/CAMELYON16
```
