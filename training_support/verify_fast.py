"""Run isolated FastRAM checks and a short A/B/C benchmark. No model weights are saved."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from .. import train as baseline
from ..data_support.wsi_data import Camelyon16WSI, collate_one_wsi
from ..dataset import add_data_arguments, load_data, load_lr, load_protocol
from ..model import build_model, parameter_counts
from ..partial_tuning import train as partial
from .lock import training_lock
from .performance import TrainingRuntime, memory_snapshot
from .runtime_config import load_runtime_config


INSTANCES_PER_REGION = {"lr": 1, "hr": partial.HR_PER_REGION, "lr_hr": 1 + partial.HR_PER_REGION}


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def seed(value):
    torch.manual_seed(value)
    random.seed(value)


def partial_config(input_mode="lr_hr"):
    name = {"lr": "config_lr_2p5e6.yaml", "lr_hr": "config_lrhr_2p5e6.yaml",
            "hr": "config_hr_1e5.yaml"}[input_mode]
    return load_runtime_config(yaml.safe_load((partial.PACKAGE_DIR / name).read_text(encoding="utf-8")), fast=True)


def check_gradients(model):
    gradients = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    if any(g is None for g in gradients.values()):
        raise AssertionError("A trainable parameter did not receive a gradient")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise AssertionError("A frozen parameter received a gradient")
    assert torch.stack([g.isfinite().all() for g in gradients.values()]).all().item()
    for branch in ("encoder", "mil"):
        assert torch.stack([g.ne(0).any() for name, g in gradients.items() if name.startswith(branch)]).any().item()
    return gradients


def check_equivalence(device):
    seed(7)
    config = partial_config()
    model = partial.build_partial_model(device)
    counts = parameter_counts(model)
    assert counts["model"] == {"total": 28_086_977, "trainable": 15_737_441}
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    lr = torch.randn((2, 3, 512, 512), device=device)
    hr = torch.randn((8, 3, 256, 256), device=device)
    outputs = []
    for checkpointing in (True, False):
        model.load_state_dict(initial, strict=True)
        model.train()
        opt = partial.make_optimizer(model, config)
        opt.zero_grad(set_to_none=True)
        calls, features = [], []
        before = model["encoder"].register_forward_pre_hook(lambda module, args: calls.append(args[0].shape[0]))
        after = model["encoder"].register_forward_hook(lambda module, args, out: features.append(out.detach().cpu()))
        seed(27)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, shape = partial.forward_bag(model, lr, hr, gradient_checkpointing=checkpointing)
        after.remove()
        assert calls == [2, 8] and shape == (10, 768)
        loss = nn.functional.cross_entropy(logits.float(), torch.ones(1, dtype=torch.long, device=device))
        loss.backward()
        before.remove()
        assert calls == ([2, 8, 8, 2] if checkpointing else [2, 8])
        gradients = {name: grad.detach().cpu().clone() for name, grad in check_gradients(model).items()}
        opt.step()
        weights = {}
        for name, param in model.named_parameters():
            weights[name] = param.detach().cpu().clone()
            if not param.requires_grad:
                torch.testing.assert_close(weights[name], initial[name], rtol=0, atol=0)
        outputs.append({"lr": features[0].float(), "hr": features[1].float(),
                        "logits": logits.detach().cpu().float(), "loss": loss.detach().cpu(),
                        "gradients": gradients, "weights": weights})
        emit("encoder_calls", gradient_checkpointing=checkpointing, calls=calls)
        del opt
    errors = {}
    for name, reference in outputs[0].items():
        result = outputs[1][name]
        maps = (reference, result) if isinstance(reference, dict) else ({"value": reference}, {"value": result})
        rtol, atol = (1e-4, 2e-6) if name == "weights" else (
            (2e-2, 2e-3) if device.type == "cuda" else (1e-5, 1e-7))
        torch.testing.assert_close(maps[0], maps[1], rtol=rtol, atol=atol)
        errors[name] = max((maps[0][key] - maps[1][key]).abs().max().item() for key in maps[0])
    emit("equivalence_pass", device=str(device), precision="bf16" if device.type == "cuda" else "fp32",
         max_absolute_difference=errors, parameters=counts)


def real_data(args, config):
    protocol = load_protocol()
    samples, provenance = load_data(protocol, args)
    root, index, digest, keys = None, None, None, None
    if config["input_mode"] in partial.HR_MODES:
        keys = json.loads(partial.HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
        root, index, digest = partial.read_hr_cache(args.fold, samples, config, keys)
    emit("data", slides=len(samples), regions=sum(s["n_regions"] for s in samples.values()),
         split_sha256=provenance[f"split_{args.fold}"]["sha256"], index_sha256=digest)
    return protocol, samples, (root, index, keys, digest)


def synthetic_sample(folder, n, with_hr, augmentation):
    rng = np.random.default_rng(57)
    patches = folder / "patches"
    patches.mkdir()
    lr, hr = [], []
    regions, keys = {}, {}

    def save(path, side):
        image = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
        Image.fromarray(image).save(path, compress_level=0)

    for i in range(n):
        path = folder / f"lr{i}.png"
        save(path, 512)
        lr.append(path)
        hr.append(folder / f"hr{i}.png")
        if with_hr:
            ids = [f"{i}_{j}.png" for j in range(partial.HR_PER_REGION)]
            for name in ids:
                save(patches / name, 256)
            keys[hashlib.sha256("/".join(hr[-1].parts[-3:]).encode()).hexdigest()] = str(i)
            regions[str(i)] = [{"filename": name} for name in ids]
    data = {"slide_id": "synthetic", "lr_paths": lr, "hr_paths": hr, "n_regions": n, "label": 1}
    return Camelyon16WSI([data], augmentation)[0], (folder, {"selector_fold": 0, "regions": regions}, keys, "synthetic")


def load_inputs(runtime, sample, sources, input_mode):
    root, index, keys, digest = sources
    return partial.load_inputs(sample, runtime.device, input_mode, root, index, keys,
                               runtime=runtime, index_sha256=digest)


def stress_step(runtime, config, model, optimizer, sample, sources, counts, step):
    mode = config["input_mode"]
    device, n = runtime.device, sample["n_regions"]
    optimizer.zero_grad(set_to_none=True)
    runtime.begin_epoch(optimizer)
    lr, hr = load_inputs(runtime, sample, sources, mode)
    lr_shape = list(lr.shape) if lr is not None else None
    hr_shape = list(hr.shape) if hr is not None else None
    emit("max_bag_step_start", step=step, regions=n, lr_shape=lr_shape, hr_shape=hr_shape,
         gradient_checkpointing=False, encoder_chunk_size=None, parameters=counts)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits, shape = partial.forward_bag(model, lr, hr, gradient_checkpointing=False)
    assert shape == (n * INSTANCES_PER_REGION[mode], 768) and logits.shape == (1, 2)
    # Arbitrary synthetic target for the stress step. No real holdout label is consumed.
    loss = nn.functional.cross_entropy(logits.float(), torch.tensor([sample["label"]], device=device))
    assert loss.isfinite().item()
    loss.backward()
    check_gradients(model)
    observed = [next(p for p in model[branch].parameters() if p.requires_grad) for branch in ("encoder", "mil")]
    previous = [p.detach().clone() for p in observed]
    optimizer.step()
    assert all(not torch.equal(old, new) for old, new in zip(previous, observed))
    torch.cuda.synchronize(device)
    emit("max_bag_step_pass", step=step, mil_input_shape=[1, *shape], logits_shape=list(logits.shape),
         loss=loss.item(), **runtime.end_epoch(counts["model"]))


def verify_bag(runtime, config, n, real, real_sources, full_encoder, scratch):
    device = runtime.device
    mode = config["input_mode"]
    sample, sources = synthetic_sample(scratch, n, mode in partial.HR_MODES, config["augmentation"])
    model = build_model(device, "all") if full_encoder else partial.build_partial_model(device)
    counts = parameter_counts(model)
    assert counts["model"]["total"] == 28_086_977
    assert counts["model"]["trainable"] == (28_086_977 if full_encoder else 15_737_441)
    opt = partial.make_optimizer(model, config)
    for step in (1, 2):
        stress_step(runtime, config, model, opt, sample, sources, counts, step)
    # Drop the synthetic graph, optimizer state and temporary input before the real forward.
    del opt, model
    runtime.cache.clear()
    torch.cuda.empty_cache()

    # Fresh weights; the synthetic update is not carried into the real-data check.
    model = build_model(device, "all") if full_encoder else partial.build_partial_model(device)
    model.eval()
    runtime.begin_epoch()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        lr, hr = load_inputs(runtime, real, real_sources, mode)
        if mode != "hr":
            uncached_lr = load_lr(real, device)
            assert torch.equal(lr, uncached_lr)
            del uncached_lr
        if mode in partial.HR_MODES:
            uncached_hr = partial.load_hr(real, *real_sources[:3], device)
            assert torch.equal(hr, uncached_hr)
            del uncached_hr
        hits_lr, hits_hr = load_inputs(runtime, real, real_sources, mode)
        if mode == "hr":
            assert lr is hits_lr is None and runtime.cache.namespace_stats("lr")["bytes"] == 0
        else:
            assert torch.equal(lr, hits_lr)
        if mode in partial.HR_MODES:
            assert torch.equal(hr, hits_hr)
        del hits_lr, hits_hr
        logits, shape = partial.forward_bag(model, lr, hr, gradient_checkpointing=False)
    torch.cuda.synchronize(device)
    assert logits.isfinite().all().item() and shape == (n * INSTANCES_PER_REGION[mode], 768)
    emit("max_real_read_forward_pass", mil_input_shape=[1, *shape], logits_shape=list(logits.shape),
         **runtime.end_epoch(counts["model"]))


def max_bag(args, device):
    config = partial_config(args.input_mode)
    config["seed"] = 1
    seed(config["seed"])
    protocol, samples, sources = real_data(args, config)
    real = max(samples.values(), key=lambda sample: len(sample["lr_paths"]))
    part = next(name for name, ids in protocol.folds[args.fold].items() if real["slide_id"] in ids)
    n = len(real["lr_paths"])
    emit("max_real_bag", slide=real["slide_id"], fold=args.fold, partition=part, regions=n,
         input_mode=args.input_mode, encoder=args.encoder)
    trainable = "all" if args.encoder == "all" else partial.TRAINABLE
    with TemporaryDirectory(prefix="e2e-fast-max-") as path:
        with TrainingRuntime(args.output, "max_bag", device, config, trainable) as runtime:
            with runtime.fold(args.fold):
                try:
                    verify_bag(runtime, config, n, real, sources, args.encoder == "all", Path(path))
                except torch.cuda.OutOfMemoryError as exc:
                    emit("max_bag_oom", regions=n, input_mode=args.input_mode, error=str(exc),
                         gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                         gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device), **memory_snapshot(device))
                    raise


def benchmark(args, device):
    config = partial_config()
    if args.augmentation_threads is not None:
        config["augmentation_threads"] = args.augmentation_threads
    config["data_cache"]["enabled"] = args.case != "A"
    config["gradient_checkpointing"] = args.case != "C"
    protocol, samples, (root, index, keys, digest) = real_data(args, config)
    split = protocol.folds[args.fold]

    def subset(partition, per_class):
        selected = []
        for label in (0, 1):
            ordered = sorted((samples[i] for i in split[partition] if samples[i]["label"] == label),
                             key=lambda s: s["n_regions"])
            selected.extend(ordered[len(ordered) * i // (per_class + 1)] for i in range(1, per_class + 1))
        return selected

    train, val = subset("train", 3), subset("val", 1)
    emit("benchmark_plan", case=args.case, repeats=args.epochs, augmentation_threads=config["augmentation_threads"],
         training_regions=[s["n_regions"] for s in train],
         validation_regions=[s["n_regions"] for s in val], fold=args.fold, threads=torch.get_num_threads(),
         environment=baseline.environment(device), code_commit=baseline.code_commit())
    seed(config["seed"])
    with TrainingRuntime(args.output, "fit", device, config, partial.TRAINABLE) as runtime:
        with runtime.fold(args.fold):
            model = partial.build_partial_model(device)
            counts = parameter_counts(model)
            optimizer = partial.make_optimizer(model, config)
            train_loader = DataLoader(Camelyon16WSI(train, config["augmentation"]), batch_size=1, shuffle=True,
                                      collate_fn=collate_one_wsi)
            val_loader = DataLoader(Camelyon16WSI(val), batch_size=1, collate_fn=collate_one_wsi)
            for epoch in range(1, args.epochs + 1):
                runtime.begin_epoch(optimizer)
                loss, _ = runtime.run_pass("train", partial.run_epoch, model, train_loader, device,
                                           config, root, index, keys, optimizer, index_sha256=digest)
                val_loss, _ = runtime.run_pass("val", partial.run_epoch, model, val_loader, device,
                                               config, root, index, keys, index_sha256=digest)
                emit("benchmark_epoch", case=args.case, epoch=epoch, train_loss=loss, val_loss=val_loss,
                     **runtime.end_epoch(counts["model"]))
            del optimizer, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("equivalence")
    bag = sub.add_parser("max-bag")
    bag.add_argument("--input-mode", choices=partial.INPUT_MODES, required=True)
    bag.add_argument("--encoder", choices=("last_stage", "all"), default="last_stage")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--case", choices=("A", "B", "C"), required=True)
    bench.add_argument("--epochs", type=int, default=4)
    bench.add_argument("--augmentation-threads", type=int, help="override the fast template (1 = serial)")
    for command in (bag, bench):
        command.add_argument("--fold", choices=range(5), type=int, default=0)
        command.add_argument("--output", type=Path, required=True, help="new directory for resource logs")
        add_data_arguments(command)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.mode != "equivalence" and device.type != "cuda":
        parser.error("max-bag and benchmark require a CUDA device")
    if args.mode == "benchmark" and args.epochs < 2:
        parser.error("benchmark needs at least two epochs to measure cold and warm passes")
    if args.mode == "benchmark" and args.augmentation_threads is not None and args.augmentation_threads < 1:
        parser.error("--augmentation-threads must be positive")
    torch.set_num_threads(args.threads)
    with training_lock(baseline.HERE):
        if args.mode == "equivalence":
            check_equivalence(device)
        else:
            args.output.mkdir(parents=True)
            if args.mode == "max-bag":
                max_bag(args, device)
            else:
                benchmark(args, device)


if __name__ == "__main__":
    main()
