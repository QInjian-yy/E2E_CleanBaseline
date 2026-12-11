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
```

新实验 YAML 可覆盖模板中的字段。用 `data_cache.enabled: false` 关闭缓存，`max_gib` 调整总像素容量，`gradient_checkpointing: true` 启用反向重算。`encoder_chunk_size: null` 按尺度整批编码，正整数只改变每次编码的图像数，MIL 仍处理同一完整 WSI Bag。`clear_hr_between_folds` 必须为 true。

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

- `epochs.jsonl` 和 `test_metrics.json` 的 `performance` 字段记录配置、参数量、该轮实际学习率和性能。`epoch_s` 包含训练、验证、指标计算及最佳 checkpoint 写入，资源采集和日志输出在计时之后。`lr_prepare_s` 和 `hr_prepare_s` 包含读取、增强、转换、归一化及 GPU 传输调用时间，属于对应 `train_s`、`val_s` 或 `test_s` 的一部分。只在整段 Train、Val 或 Test 后同步 CUDA。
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
