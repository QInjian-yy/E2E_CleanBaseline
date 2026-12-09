"""Verify the migrated recipe with the official weights and synthetic 512px bags."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

from .. import dataset
from ..model import build_model, forward_bag, parameter_counts
from ..train import CONFIG as CLEAN_CONFIG
from . import train


def check_protocol(config):
    clean = yaml.safe_load(CLEAN_CONFIG.read_text(encoding="utf-8"))
    for key in ("seed", "precision", "encoder_chunk_size", "augmentation"):
        assert config[key] == clean[key], key
    protocol = train.load_protocol()
    assert len(protocol.slides) == 393 and tuple(protocol.folds) == train.FOLDS
    assert sum(slide["n_regions"] for slide in protocol.slides.values()) == 6531
    for fold, split in protocol.folds.items():
        train_ids, val_ids, test_ids = (set(split[key]) for key in ("train", "val", "test"))
        assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
        counts, weights = train.balanced_class_weights(protocol.slides[slide] for slide in split["train"])
        expected = ([140, 96], [139, 96], [139, 96], [140, 96], [141, 96])
        assert counts == expected[fold]
        np.testing.assert_allclose(weights, [2 * counts[1] / sum(counts), 2 * counts[0] / sum(counts)])
        print(f"Seed123 fold {fold}: Train counts {counts}, balanced weights {weights}")


def inspect_forward(model, images, config):
    shapes = defaultdict(list)
    encoder, mil = model["encoder"], model["mil"]
    watch = {f"stage_{idx}": module for idx, module in enumerate(encoder.stages)}
    watch.update(encoder=encoder, mil=mil, projection=mil.feature, attention_plus=mil.attn_plus_fn,
                 slide_projection=mil.proj, classifier=mil.classifier)
    hooks = []
    for name, module in watch.items():
        hooks.append(module.register_forward_hook(
            lambda module, args, out, name=name: shapes[name].append((tuple(args[0].shape), tuple(out.shape)))
        ))
    with torch.inference_mode(), torch.autocast(images.device.type, dtype=torch.bfloat16,
                                                enabled=config["precision"] == "bf16"):
        logits = forward_bag(model, images, config["encoder_chunk_size"])
    for hook in hooks:
        hook.remove()
    return logits, shapes


def check_equivalence(device, config):
    for seed in (torch.manual_seed, random.seed):
        seed(config["seed"])
    pure = build_model(device, "all").eval()
    for seed in (torch.manual_seed, random.seed):
        seed(config["seed"])
    optimized = train.build_optimized_model(device).eval()
    assert [(name, type(module)) for name, module in pure.named_modules()] == [
        (name, type(module)) for name, module in optimized.named_modules()
    ]
    pure_state, optimized_state = pure.state_dict(), optimized.state_dict()
    assert list(pure_state) == list(optimized_state)
    assert all(torch.equal(tensor, optimized_state[name]) for name, tensor in pure_state.items())
    pure_counts, opt_counts = parameter_counts(pure), parameter_counts(optimized)
    assert pure_counts["model"]["total"] == opt_counts["model"]["total"] == 28086977
    encoder = optimized["encoder"]
    assert encoder.norms[-1] is encoder.norm
    expected = {id(p) for module in (encoder.stages[-1], encoder.downsample_layers[-1], optimized["mil"])
                for p in module.parameters()}
    assert {id(p) for p in optimized.parameters() if p.requires_grad} == expected
    print(f"Identical module tree and {len(pure_state)} state tensors. Pure {pure_counts}; optimized {opt_counts}")

    for n in (1, 5, 61 if device.type == "cuda" else 5):
        images = torch.randn(n, 3, 512, 512, device=device)
        reference, reference_shapes = inspect_forward(pure, images, config)
        logits, shapes = inspect_forward(optimized, images, config)
        assert torch.equal(reference, logits) and shapes == reference_shapes
        assert logits.shape == (1, 2) and logits.isfinite().all()
        assert shapes["encoder"] == [(tuple(images.shape), (n, 768))]
        assert shapes["mil"] == [((1, n, 768), (1, 2))]
        assert shapes["projection"][0][-1] == (1, n, 256)
        assert shapes["attention_plus"] == [((1, 8, n, 32), (1, 8, n, 1))]
        assert shapes["slide_projection"][0][-1] == (1, 256)
        print(f"Identical eval N={n}: {shapes['encoder']} -> {shapes['mil']}")
    return optimized


def check_update(model, device, config):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = train.make_optimizer(model, config)
    rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert rates == {"encoder_decay": 2.5e-6, "encoder_no_decay": 2.5e-6,
                     "head_decay": 2e-4, "head_no_decay": 2e-4}
    for group in optimizer.param_groups:
        decay = group["name"] in ("encoder_decay", "head_decay")
        assert group["weight_decay"] == (0.01 if decay else 0.0)
        assert all((p.ndim > 1) == decay for p in group["params"])
        assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
    weights = torch.tensor(train.balanced_class_weights([{"label": 0}] * 140 + [{"label": 1}] * 96)[1],
                           dtype=torch.float32, device=device)
    epsilon = config["label_smoothing"]
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=epsilon)
    logits = torch.tensor([[1.25, -0.75]], device=device)
    for label in (0, 1):
        target = torch.tensor([label], device=device)
        typical = torch.full_like(logits, epsilon / 2)
        typical[0, label] += 1.0 - epsilon
        expected = -(logits.log_softmax(1) * typical * weights).sum() / weights[label]
        torch.testing.assert_close(criterion(logits, target), expected)
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}

    n = 61 if device.type == "cuda" else 5
    model.train()
    images = torch.randn(n, 3, 512, 512, device=device)
    label = torch.tensor([1], device=device)
    encoder_inputs = []
    hook = model["encoder"].register_forward_pre_hook(
        lambda module, args: encoder_inputs.append(tuple(args[0].shape))
    )
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
        logits = forward_bag(model, images, config["encoder_chunk_size"])
    hook.remove()
    assert encoder_inputs == [tuple(images.shape)]
    loss = criterion(logits.float(), label)
    assert loss.dtype == torch.float32 and loss.isfinite()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all()
        else:
            assert p.grad is None
    optimizer.step()
    updated = set()
    for name, p in model.named_parameters():
        if not torch.equal(p.detach().cpu(), before[name]):
            assert p.requires_grad, name
            updated.add(name.split(".")[0])
    assert updated == {"encoder", "mil"}
    print(f"N={n} CE={loss.item():.6f}; both trainable groups updated; frozen parameters unchanged")
    if device.type == "cuda":
        print(f"CUDA peak allocated {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")

    scheduler = train.make_scheduler(optimizer, config)
    for _ in range(5):
        scheduler.step(1.0)
    assert [group["lr"] for group in optimizer.param_groups] == list(rates.values())
    scheduler.step(1.0)
    assert [group["lr"] for group in optimizer.param_groups] == [lr * 0.5 for lr in rates.values()]
    scheduler.step(0.95)
    assert scheduler.best == 0.95 and scheduler.num_bad_epochs == 0
    for _ in range(60):
        scheduler.step(0.95)
    assert all(group["lr"] == 1e-6 for group in optimizer.param_groups)
    reference_auc, stale = -math.inf, 0
    for epoch in range(1, 18):
        auc = 0.9 if epoch < 5 else 0.6005 if epoch == 8 else 0.6
        reference_auc, stale = train.early_stopping_status(epoch, auc, reference_auc, stale, config)
        if epoch < 17:
            assert stale < 12
    assert stale == 12 and reference_auc == 0.6
    print("Plateau reduces after five non-improving loss epochs and reaches 1e-6; early stopping triggers at 17")


def check_short_run(device, config):
    # Use real data-loader and fit/test entry points with a small, disjoint synthetic index.
    with TemporaryDirectory(prefix="eupe-abmilx-v1-") as scratch:
        root = Path(scratch)
        rng = np.random.default_rng(41)
        samples = {}
        parts = [[f"s{fold}_{label}" for label in (0, 1)] for fold in train.FOLDS]
        parts[0].append("s0_extra_normal")
        for part in parts:
            for slide in part:
                label = int(slide.endswith("_1"))
                path = root / f"{slide}.png"
                pixels = rng.integers(32 + 64 * label, 160 + 64 * label, (512, 512, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(path)
                samples[slide] = {"slide_id": slide, "label": label, "n_regions": 1,
                                  "lr_paths": [path], "hr_paths": [root / "missing-hr.png"]}
        folds = {i: {"test": parts[i], "val": parts[(i + 1) % 5],
                     "train": [slide for j, part in enumerate(parts) if j not in (i, (i + 1) % 5) for slide in part]}
                 for i in train.FOLDS}
        sources = {f"official_{part}": {"root": f"/archived/{part}"} for part in ("train", "test")}
        data = {f"official_{part}_manifest": {"data_root": str(root / part),
                "sha256": hashlib.sha256(part.encode()).hexdigest()} for part in ("train", "test")}
        cfg = root / "config.yaml"
        cfg.write_text(yaml.safe_dump(dict(config, epochs=2)), encoding="utf-8")
        args = SimpleNamespace(config=cfg, device=str(device), data_root=root, train_root=None, test_root=None)
        folder = root / "run"
        stdout = io.StringIO()
        with patch.object(train, "load_protocol", return_value=SimpleNamespace(folds=folds, sources=sources)), \
             patch.object(dataset, "load_camil_samples", return_value=(samples, data)) as load:
            with patch.object(train, "balanced_class_weights", wraps=train.balanced_class_weights) as weights, \
                 patch.object(train, "balanced_threshold", wraps=train.balanced_threshold) as thresholds, \
                 redirect_stdout(stdout):
                train.fit_run(args, folder)
            assert not list(folder.glob("fold_*/test_predictions.csv"))
            assert len(weights.call_args_list) == len(thresholds.call_args_list) == 5
            for fold, (weight_call, threshold_call) in enumerate(zip(weights.call_args_list, thresholds.call_args_list)):
                assert {row["slide_id"] for row in weight_call.args[0]} == set(folds[fold]["train"])
                assert {row["slide_id"] for row in threshold_call.args[0]} == set(folds[fold]["val"])
            with patch.object(train, "balanced_threshold", side_effect=AssertionError("Test searched a threshold")), \
                 redirect_stdout(stdout):
                train.test_run(args, folder)
            assert all(call.kwargs["require_hr"] is False for call in load.call_args_list)
            assert all(call.kwargs["train_root"] == root / "train" for call in load.call_args_list)
            assert all(call.kwargs["test_root"] == root / "test" for call in load.call_args_list)

        summary = json.loads((folder / "test_summary.json").read_text(encoding="utf-8"))
        assert [row["fold"] for row in summary["folds"]] == list(train.FOLDS)
        for row in summary["folds"]:
            fold = row["fold"]
            fold_dir = folder / f"fold_{fold}"
            history = [json.loads(line) for line in (fold_dir / "epochs.jsonl").read_text().splitlines()]
            assert len(history) == 2 and row["best_epoch"] == max(history, key=lambda epoch: epoch["val"]["auc"])["epoch"]
            assert row["test"]["fixed_0_5"]["auc"] == row["test"]["dynamic"]["auc"]
            with (fold_dir / "test_predictions.csv").open(newline="", encoding="utf-8") as file:
                predictions = list(csv.DictReader(file))
            assert {r["slide_id"] for r in predictions} == set(folds[fold]["test"])
            for pred in predictions:
                assert int(pred["prediction_dynamic"]) == int(float(pred["prob_tumor"]) >= row["decision_threshold"])
        for label, reducer in (("mean", mean), ("std", stdev)):
            for key in summary[label]["dynamic"]:
                assert summary[label]["dynamic"][key] == reducer(row["test"]["dynamic"][key] for row in summary["folds"])
    print("Synthetic five folds x two epochs passed: highest Val AUC saved, Train-only weights, Val-only thresholds, dual Test metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    device = torch.device(parser.parse_args().device)
    torch.set_num_threads(4)
    config = yaml.safe_load(train.CONFIG.read_text(encoding="utf-8"))
    check_protocol(config)
    if device.type == "cpu":
        config["precision"] = "fp32"
    model = check_equivalence(device, config)
    check_update(model, device, config)
    del model
    check_short_run(device, config)
    print(f"PASS optimized_v1 {device} {config['precision']}")


if __name__ == "__main__":
    main()
