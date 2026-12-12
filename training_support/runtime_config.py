"""Resolve and validate runtime choices without changing legacy YAML behavior."""

from math import isfinite
from pathlib import Path

import yaml


DEFAULTS = Path(__file__).with_name("defaults.yaml")
GIB = 1024 ** 3


def load_runtime_config(config, *, fast=False, recipe_keys=None):
    """Resolve shared settings; explicit recipe values take precedence over the template."""
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping for the training configuration")
    defaults = yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))
    if recipe_keys is not None:
        unknown = set(config) - set(defaults) - set(recipe_keys)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cache = config.get("data_cache", {})
    if not isinstance(cache, dict):
        raise ValueError("data_cache must be a mapping")
    cache_defaults = defaults["data_cache"]
    unknown = set(cache) - set(cache_defaults)
    if unknown:
        raise ValueError(f"Unknown data_cache keys: {sorted(unknown)}")
    enabled = fast or "data_cache" in config
    cache = {**cache_defaults, "enabled": enabled, **cache}
    for name in ("enabled", "retain_lr_across_folds", "clear_hr_between_folds"):
        if type(cache[name]) is not bool:
            raise ValueError(f"data_cache.{name} must be a boolean")
    if not cache["clear_hr_between_folds"]:
        raise ValueError("data_cache.clear_hr_between_folds must be true")
    if cache["dtype"] != "uint8" or cache["policy"] != "lru":
        raise ValueError("data_cache requires dtype uint8 and policy lru")
    gib = cache["max_gib"]
    if (type(gib) not in (int, float) or gib * GIB < 1
            or (type(gib) is float and not isfinite(gib * GIB))):
        raise ValueError("data_cache.max_gib must be a finite positive capacity of at least one byte")
    checkpointing = config.get("gradient_checkpointing", defaults["gradient_checkpointing"] if fast else True)
    if type(checkpointing) is not bool:
        raise ValueError("gradient_checkpointing must be a boolean")
    chunk = config.get("encoder_chunk_size", defaults["encoder_chunk_size"])
    if chunk is not None and (type(chunk) is not int or chunk < 1):
        raise ValueError("encoder_chunk_size must be null or a positive integer")
    threads = config.get("augmentation_threads", defaults["augmentation_threads"] if fast else 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("augmentation_threads must be a positive integer")
    return {**config, "data_cache": cache, "gradient_checkpointing": checkpointing,
            "encoder_chunk_size": chunk, "augmentation_threads": threads}


def cache_limit(config):
    cache = config["data_cache"]
    return int(cache["max_gib"] * GIB) if cache["enabled"] else 0


def add_runtime_arguments(parser):
    parser.add_argument("--fast-runtime", action="store_true",
                        help="use the shared FastRAM defaults for omitted runtime keys")
