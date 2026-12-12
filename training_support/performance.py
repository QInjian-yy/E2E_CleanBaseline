"""Cache scope, timing, and resource observations shared by Fit and Test."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from ..data_support.ram_cache import FastRAMCache
from .runtime_config import cache_limit


def _proc_kib(path, key):
    try:
        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    return None


def _driver_process_memory():
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
        )
        values = []
        for row in query.stdout.splitlines():
            fields = row.split(",")
            if len(fields) == 2 and fields[0].strip() == str(os.getpid()):
                values.append(int(fields[1]))
        return sum(values) * 1024 ** 2 if values else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def memory_snapshot(device):
    return {
        "rss_bytes": _proc_kib("/proc/self/status", "VmRSS"),
        "rss_peak_bytes": _proc_kib("/proc/self/status", "VmHWM"),
        "system_mem_available_bytes": _proc_kib("/proc/meminfo", "MemAvailable"),
        "system_file_cached_bytes": _proc_kib("/proc/meminfo", "Cached"),
        "gpu_process_memory_bytes": _driver_process_memory() if device.type == "cuda" else None,
    }


class TrainingRuntime:
    """Exactly one instance per Fit or Test phase. Models stay in the trainer's fold scope."""

    def __init__(self, folder, phase, device, config, encoder_trainable):
        self.log_path = folder / f"{phase}_resources.jsonl"
        self.phase = phase
        self.device = device
        self.cuda = device.type == "cuda"
        self.config = config
        self.encoder_trainable = encoder_trainable
        self.cache = FastRAMCache(cache_limit(config))
        self.augmentation_threads = config.get("augmentation_threads", 1)
        self.augmentation_pool = None

    def _cache_stats(self):
        stats = self.cache.stats()
        for scale in ("lr", "hr"):
            stats.update({f"{scale}_cache_{key}": value
                          for key, value in self.cache.namespace_stats(scale).items()})
        return stats

    def _event(self, event, **data):
        row = {"event": event, "phase": self.phase, **self._cache_stats(), **data}
        line = json.dumps(row, allow_nan=False)
        print(f"[fast-wsi] {line}", flush=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def __enter__(self):
        free = total = None
        if self.cuda:
            free, total = torch.cuda.mem_get_info(self.device)
        self._event("phase_start", **memory_snapshot(self.device),
                    gpu_free_bytes=free, gpu_total_bytes=total,
                    data_cache=self.config["data_cache"],
                    augmentation_threads=self.augmentation_threads,
                    gradient_checkpointing=self.config["gradient_checkpointing"],
                    encoder_chunk_size=self.config["encoder_chunk_size"],
                    precision=self.config["precision"], encoder_trainable=self.encoder_trainable)
        if self.augmentation_threads > 1:
            self.augmentation_pool = ThreadPoolExecutor(self.augmentation_threads, thread_name_prefix="wsi-augment")
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.augmentation_pool is not None:
            self.augmentation_pool.shutdown(wait=True, cancel_futures=True)
            self.augmentation_pool = None
        self.cache.clear()
        self._event("phase_release", failed=exc_type is not None, **memory_snapshot(self.device))

    @contextmanager
    def fold(self, index):
        self.fold_index = index
        self.fold_peak_allocated = self.fold_peak_reserved = 0
        try:
            yield
        finally:
            self.cache.clear_namespace("hr")
            if not self.config["data_cache"]["retain_lr_across_folds"]:
                self.cache.clear_namespace("lr")
            if self.cache.namespace_stats("hr")["bytes"]:
                raise RuntimeError(f"HR cache still holds pixels after fold {index}")
            if self.cuda:
                torch.cuda.empty_cache()
            self._event("fold_release", fold=index, **memory_snapshot(self.device),
                        fold_gpu_peak_allocated_bytes=self.fold_peak_allocated if self.cuda else None,
                        fold_gpu_peak_reserved_bytes=self.fold_peak_reserved if self.cuda else None)

    def begin_epoch(self, optimizer=None):
        self.cache.reset_epoch_stats()
        self.times = Counter()
        self.rates = ({group.get("name", str(index)): group["lr"]
                       for index, group in enumerate(optimizer.param_groups)} if optimizer is not None else None)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.perf_counter()

    def prepare(self, scale, reader, *args, **kwargs):
        start = time.perf_counter()
        pixels = reader(*args, **kwargs, cache=self.cache, executor=self.augmentation_pool)
        self.times[f"{scale}_prepare_s"] += time.perf_counter() - start
        return pixels

    def run_pass(self, phase, run_epoch, *args, **kwargs):
        start = time.perf_counter()
        result = run_epoch(*args, **kwargs, runtime=self)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self.times[f"{phase}_s"] += time.perf_counter() - start
        return result

    def end_epoch(self, counts):
        epoch_s = time.perf_counter() - self.start
        allocated = reserved = None
        if self.cuda:
            allocated = torch.cuda.max_memory_allocated(self.device)
            reserved = torch.cuda.max_memory_reserved(self.device)
            self.fold_peak_allocated = max(allocated, self.fold_peak_allocated)
            self.fold_peak_reserved = max(reserved, self.fold_peak_reserved)
        return {
            "epoch_s": epoch_s,
            **{name: self.times[name] for name in ("train_s", "val_s", "test_s", "lr_prepare_s", "hr_prepare_s")},
            **self._cache_stats(), **memory_snapshot(self.device),
            "gpu_peak_allocated_bytes": allocated,
            "gpu_peak_reserved_bytes": reserved,
            "fold_gpu_peak_allocated_bytes": self.fold_peak_allocated if self.cuda else None,
            "fold_gpu_peak_reserved_bytes": self.fold_peak_reserved if self.cuda else None,
            "gradient_checkpointing": self.config["gradient_checkpointing"],
            "gradient_checkpointing_active": self.phase == "fit" and self.config["gradient_checkpointing"],
            "encoder_chunk_size": self.config["encoder_chunk_size"],
            "augmentation_threads": self.augmentation_threads,
            "encoder_trainable": self.encoder_trainable,
            "precision": self.config["precision"],
            "total_parameters": counts["total"],
            "trainable_parameters": counts["trainable"],
            "lr": self.rates,
        }
