# FastRAM 与训练效率设置

新实验使用仓库统一的运行时模板。`bash launch_fast.sh` 会为 Fit 加上 `--fast-runtime`，命令行直接调用 Fit 也可显式加该参数。旧启动命令和旧 YAML 没有显式启用这些选项时，继续使用无像素缓存、训练开启梯度重算和原分块大小的历史行为。每次 Fit 把实际生效的配置写入 `run.json`，Test 从该记录读回。

```yaml
data_cache:
  enabled: true
  max_gib: 12
  dtype: uint8
  policy: lru
  retain_lr_across_folds: true
  clear_hr_between_folds: true
gradient_checkpointing: false
encoder_chunk_size: null
augmentation_threads: 4
```

新实验 YAML 可覆盖模板中的字段。用 `data_cache.enabled: false` 关闭缓存，`max_gib` 调整总像素容量，`gradient_checkpointing: true` 启用反向重算。`encoder_chunk_size: null` 按尺度整批编码，正整数只改变每次编码的图像数，MIL 仍处理同一完整 WSI Bag。`clear_hr_between_folds` 必须为 true。

## WSI 内并行增强

三个入口共用 `augmentation_threads`。快速模板默认用 4 个 CPU 工作线程，配方写 `augmentation_threads: 1` 即可串行执行。常规启动和历史 `run.json` 缺少该字段时沿用串行行为。生效值会写入 `run.json`、阶段开始日志和逐轮 `performance`。

主线程按原顺序为每个 Region 抽取一份增强参数、访问共享 FastRAM，并为每张图指定输出位置。工作线程只处理独立的 PIL 图像副本，同一 Region 的 LR 和四张 HR 共用增强参数。主线程等这一尺度全部完成后再统一转换张量、归一化、传到 GPU。验证和测试没有随机增强，直接读取原图。线程池跨轮、跨折复用，在阶段结束或异常退出时关闭。

## 运行和查看指标

从 GPU-3090 的项目根目录执行。`TRAIN_PYTHON` 指向实际存在的 Conda 环境。`launch_fast.sh` 支持 `baseline`、`optimized` 和 `partial`。部分微调入口显式指定对应 LR 或 LR+HR 配置。

```bash
cd /home/ubuntu/projects/E2E_CleanBaseline
export TRAIN_PYTHON="$HOME/miniconda3/envs/wsi/bin/python"
run="eupe_fast_lrhr_$(date +%Y%m%d_%H%M%S)"
mkdir -p partial_tuning/runs
log="$PWD/partial_tuning/runs/$run.log"
screen -L -Logfile "$log" -dmS "$run" \
  bash launch_fast.sh partial "$run" \
  --config partial_tuning/config_lrhr_2p5e6.yaml --device cuda:0 --data-root /data/CAMELYON16
tail -F "$log"
```

每组串行完成 Fit、Test，两个阶段各启动一个 Python 进程。现有多组比较脚本 `partial_tuning/launch_four_serial.sh` 逐组执行完整 Fit/Test，可加 `--fast-runtime`。项目锁 `.training.lock` 在整个队列期间保持锁定，阻止本工作区的另一标准入口同时运行。启动和部署前还需检查历史手工任务和 GPU 进程。

```bash
screen -ls
pgrep -af 'python.*E2E_CleanBaseline'
nvidia-smi
free -h
df -h /data
root="partial_tuning/runs/$run"
tail -n 1 "$root/fold_0/epochs.jsonl"
cat "$root/fit_resources.jsonl" "$root/test_resources.jsonl"
```

## 缓存与模型接口

- `FastRAMCache(limit_bytes)` 创建一个预算。使用 `with cache.get(path, (width, height), namespace=..., version=...) as image` 取得单次使用的 PIL 图像。可调用 `open_image(..., cache=None)` 走相同的磁盘读取接口。`stats()`、`namespace_stats()` 和 `reset_epoch_stats()` 用于逐轮统计。
- LR 用 `load_lr(..., cache=cache)`，按历史顺序先增强再转 RGB。LR 原文件为非 RGB 时沿用原模式执行增强，每次直接读取。HR 先转 RGB，再使用该 LR Region 的同一份增强参数。HR 数据加载仍验证折号、Region 覆盖和 SHA-256，缓存键包含规范化全路径、尺寸、命名空间、Fold 和 HR 索引版本。
- 缓存始终只保留只读的 RGB `uint8` 数组。Pillow 操作、Tensor 转换和归一化作用在本次访问的图像上。缓存按需填充，Fold 的 Train/Val 可共享其原始像素，Test 单独运行。按 6,531 个 Region 估算，全量 LR 像素约 4.78 GiB，一折 HR 像素约 4.78 GiB，合计约 9.57 GiB。
- `TrainingRuntime` 为整个 Fit 或 Test 提供一个缓存实例。每折的模型、优化器和调度器在该折函数结束后释放。`clear_namespace("hr")` 在折结束时清空该折 HR，`clear()` 在阶段退出时清空全部像素。常规异常和 KeyboardInterrupt 经过清理，进程被强制终止时由操作系统回收普通进程内存。
- 更换模型时继续用同一数据加载器。Encoder 可调用 `encode_regions(encoder, images, chunk_size, gradient_checkpointing=...)`，将所有特征交给一次 MIL 聚合。梯度重算开关不参与保存或加载按 Val AUC 选出的 `best.pt`。

## 监控字段

- `epochs.jsonl` 和 `test_metrics.json` 的 `performance` 字段记录配置、参数量、该轮实际学习率和性能。纯净版和部分微调版的学习率 `0`、`1` 分别对应 Encoder 和 MIL。`epoch_s` 包含训练、验证、指标计算及最佳 checkpoint 写入，资源采集和日志输出在计时之后。`lr_prepare_s` 和 `hr_prepare_s` 包含读取、增强、转换、归一化及 GPU 传输调用时间，属于对应 `train_s`、`val_s` 或 `test_s` 的一部分。只在整段 Train、Val 或 Test 后同步 CUDA。
- `cache_hits`、`cache_misses`、`cache_evictions` 及 LR/HR 命中率是当轮增量，未启用缓存时普通读图计为 miss。`cache_bytes` 是当前缓存像素量，`cache_peak_bytes` 是当轮峰值，`cache_run_peak_bytes` 是该 Fit 或 Test 阶段的像素峰值。LR/HR 字节数合计受同一预算约束。
- `rss_bytes` 和 `rss_peak_bytes` 是 Linux 进程驻留内存和历史峰值。`system_mem_available_bytes` 和 `system_file_cached_bytes` 分别来自 `/proc/meminfo` 的 MemAvailable 和 Cached。清空缓存后分配器可以复用空闲内存，RSS 可能延后下降，独立进程退出是组间回收边界。
- `gpu_peak_allocated_bytes` 和 `gpu_peak_reserved_bytes` 是该轮 PyTorch 峰值，`fold_gpu_peak_*` 取本折各轮最大值。`gpu_process_memory_bytes` 是采样时 NVIDIA 驱动报告的当前 PID 总 GPU 内存。不可获得的指标写为 JSON `null`。
- `fit_resources.jsonl` 和 `test_resources.jsonl` 记录阶段开始、折结束和阶段清理事件。`phase_release` 的 `cache_entries` 和 `cache_bytes` 均应为 0。

## 验证

单元测试可在项目父目录运行。需要现有训练依赖，缓存和加载器测试使用临时合成图像。

```bash
python -B -m unittest discover -s E2E_CleanBaseline/tests -v
```

以下命令从服务器项目根目录执行。保留每个独立进程的日志和输出目录。最大 Bag 检查先读取真实协议，用合成同尺寸 Bag 连续执行两次 BF16 更新，覆盖已有 AdamW 状态，再用初始权重核实最大真实 Bag 的缓存像素一致性和推理。A/B/C 使用同一 Fold 0 的六张 Train 和两张 Val WSI，分别比较无缓存加重算、缓存加重算、缓存且关闭重算。首轮是应用缓存冷态，后续为热态。操作系统页缓存不清空。

```bash
check=$(mktemp -d /data/e2e-fast-verify.XXXXXXXX)
verify=( "$TRAIN_PYTHON" -B -u -m E2E_CleanBaseline.training_support.verify_fast --device cuda:0 )
"${verify[@]}" equivalence > "$check/equivalence.log" 2>&1
"${verify[@]}" max-bag --input-mode lr --encoder all --output "$check/max-lr" > "$check/max-lr.log" 2>&1
"${verify[@]}" max-bag --input-mode lr_hr --output "$check/max-lrhr" > "$check/max-lrhr.log" 2>&1
for case in A B C; do
  "${verify[@]}" benchmark --case "$case" --epochs 4 --output "$check/$case" > "$check/$case.log" 2>&1 || break
done
```

同一验证流程发生 OOM 时停止该项，记录输入、显存及异常，保留其余配置。调整 Encoder、微调范围、输入尺寸、HR 数量或输入方式后重新执行对应最大 Bag 验证，再启动正式训练。

## GPU-3090 并行增强实测（2026-12-12）

使用 4 个增强线程和系统默认的 10 个 PyTorch CPU 线程，按第五组的配置复跑 Fold 0 前两轮，每轮覆盖 236 张训练切片和 79 张验证切片。两轮的训练损失、验证损失及全部 7 项验证指标与原始日志逐项一致。下表是同一台服务器分时运行的结果，首轮还受磁盘和操作系统页缓存影响。[第五组原始逐轮记录](../second/eupe_abmilx_lrhr_enc2p5e6_fast_g5_20261212_073045/fold_0/epochs.jsonl)

| 完整 Fold 0 | 原版每轮 | 4 线程每轮 | 耗时减少 | 原版图像准备 | 4 线程图像准备 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 轮，冷缓存 | 309.72 秒 | 214.04 秒 | 30.9% | 273.82 秒 | 178.70 秒 |
| 第 2 轮，热缓存 | 183.69 秒 | 119.79 秒 | 34.8% | 148.84 秒 | 84.84 秒 |

第 2 轮 25,870 次取图全部命中。两次运行的 FastRAM 像素缓存峰值均为 7.58 GiB，进程显存逐轮采样均为 6.22 GiB。前两轮进程 RSS 峰值从 12.10 GiB 降到 9.85 GiB。复跑结束时缓存已清空。

### 线程数对照

沿用方案 C、同一批 6 张训练切片和 2 张验证切片，每轮共 131 张 LR 和 524 张 HR。每种配置独立运行 5 轮，表中取热缓存第 2–5 轮的平均值，单位为秒。每轮包含端到端训练和验证。原版为 `5618807`，并行实现在 `03e9d74`，`33da414` 将快速模板设为 4 线程。

| 增强线程 | 每轮，PyTorch 10 线程 | 每轮，PyTorch 2 线程 | 图像准备，PyTorch 10 线程 |
| --- | ---: | ---: | ---: |
| 改动前串行 | 4.398 | — | 3.517 |
| 1 | 4.689 | 4.388 | 3.822 |
| 2 | 3.354 | 3.391 | 2.480 |
| 4 | 3.109 | 3.262 | 2.235 |
| 6 | 3.314 | 3.504 | 2.427 |
| 8 | 3.432 | 3.700 | 2.554 |

服务器默认的 10 个 PyTorch CPU 线程配合 4 个增强线程时，这批切片的每轮耗时比改动前减少 29.3%，图像准备耗时减少 36.5%。各组 5 轮的训练和验证损失逐轮相同，热缓存命中率均为 100%，各组进程显存最高采样值均为 2.46 GiB。复测时用上文的 `verify` 和 `check` 变量，`--threads` 控制 PyTorch CPU 线程，`--augmentation-threads` 控制图像增强线程。

```bash
for n in 1 2 4 6 8; do
  "${verify[@]}" --threads 10 benchmark --case C --epochs 5 --augmentation-threads "$n" \
    --output "$check/aug$n" > "$check/aug$n.log" 2>&1 || break
done
```

两张真实训练切片分别含 8 和 60 个 Region。对照原版，1、2、4、6、8 线程冷读和热读的 LR/HR 张量逐元素相同，Python、PyTorch CPU 和 CUDA 随机状态一致。用含 8 个 Region 的切片对照原版与 8 线程的一次 BF16 更新，logits、损失、梯度和更新后参数最大绝对差均为 0。

4 线程最大 Bag 测试覆盖 61 张 LR，另一路为 61 张 LR 加 244 张 HR。两次合成数据更新的进程显存最高采样值分别为 22.06 GiB（LR 全微调）和 5.55 GiB（LR+HR 部分微调），最大真实 Bag 读取与推理均通过。Windows 与 GPU-3090 各通过 15 项单测，`optimized_v1` 的合成数据五折各两轮 Fit/Test 也通过。原始验证日志位于 GPU-3090 的 `/data/e2e-augmentation-verify.6s5jNj3v`。

## GPU-3090 实测（2026-12-11）

RTX 3090 使用现有 `wsi` 环境，PyTorch 2.4.1、torchvision 0.19.1、CUDA 12.1 wheel，BF16。A/B/C 和 BF16 等价性检查使用训练代码提交 `797ae3265f131790c8f7128f5a0fe2d90d59c1ea`。两步最大 Bag 复核和 Linux 单元测试使用 `3160d94d439f8604420536d5eb9ff932062e20a5`，两次提交的训练实现相同。

Windows 和 Linux 单元测试各 12 项通过。官方模型的 CPU FP32 和 CUDA BF16 等价性测试中，开关两种模式的 LR/HR 特征、MIL logits、loss、梯度和更新后参数的最大绝对差均为 0。Checkpointing 开启时的 Encoder 调用规模为 `[2, 8, 8, 2]`，关闭时为 `[2, 8]`。原 `optimized_v1.verify` 的 CUDA BF16 回归也通过，包括合成数据五折每折两轮、最高 Val AUC 保存、仅训练集计算类别权重和仅验证集取阈值。

**最大 Bag。** 真实协议中的 `test_033` 有 61 个 Region，属于 Fold 0 Test。两组均用合成同尺寸图像执行两次更新，随后换回初始权重，用真实样本核实冷读、热读、无缓存 Tensor 逐元素相同并完成推理。下表 GPU 峰值取两个训练 Step 的最大值，驱动和 RSS 取这两个 Step 的最高采样值。

| 配置 | 输入 | Peak allocated | Peak reserved | 驱动显存 | RSS | 最低 MemAvailable | 缓存像素 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR，全部参数微调 | 61 × 512² | 20.58 GiB | 21.74 GiB | 22.06 GiB | 1.39 GiB | 28.83 GiB | 45.75 MiB |
| LR+HR，最后 Stage 微调 | 61 × 512² + 244 × 256² | 3.87 GiB | 5.23 GiB | 5.55 GiB | 1.50 GiB | 28.39 GiB | 91.50 MiB |

两次更新均完成，未发生 OOM。全量微调 LR 实测接近单卡容量，记录来自两个连续最大 Step。LR+HR 的显存结果对应最后一层下采样和最后 Stage 微调。

**A/B/C 效率短测。** 每轮读取相同的六张 Train 和两张 Val WSI，合计 131 张 LR 和 524 张 HR。三个独立进程各测四轮，热态为第 2–4 轮均值。数据准备时间是热态 LR+HR 之和，显存是四轮中的最大统计值或最高采样值。

| 方案 | 首轮 | 热态每轮 | 热态数据准备 | 热态命中率 | 缓存像素 | RSS 最高采样 | GPU allocated / reserved / 驱动 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 无 FastRAM，开重算 | 6.80 s | 6.07 s | 5.05 s | 0% | 0 | 1.42 GiB | 1.27 / 1.86 / 2.18 GiB |
| B FastRAM，开重算 | 6.77 s | 4.52 s | 3.50 s | 100% | 196.5 MiB | 1.66 GiB | 1.27 / 1.86 / 2.18 GiB |
| C FastRAM，关重算 | 6.59 s | 4.43 s | 3.54 s | 100% | 196.5 MiB | 1.65 GiB | 1.68 / 2.14 / 2.46 GiB |

B 较 A 热态耗时减少约 25.6%。C 较 B 再减少约 2.1%，C 较 A 合计约 1.37 倍，每轮耗时减少约 27.1%。这个八张 WSI 的子集主要受数据准备耗时影响。热态实测容量为该子集的像素量，全量单折约 9.57 GiB 为按数据尺寸计算的估算。

B/C 折结束日志显示 HR 为 0、LR 仍保留 103,022,592 bytes，阶段结束后均为 0 条目、0 bytes。Windows/Linux 的生命周期测试另外验证了跨折 LR 命中、下一折 HR 重读、Test 新建缓存、异常清理和独立进程退出后可重新取得锁。原始验证日志在 GPU-3090 的 `/data/e2e-fast-verify.c7zoDy6r`。
