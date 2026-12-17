"""Compare partial EUPE fine-tuning and cached LR/HR inputs with official ABMILX."""

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, stdev

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms.functional import normalize
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score

from ..data_support.augmentation import AugmentedPath
from ..data_support.camil_data import FOLDS, make_camil_datasets
from ..data_support.wsi_data import collate_one_wsi, load_images
from ..dataset import RGB_MEAN, RGB_STD, add_data_arguments, load_data, load_lr, load_protocol
from ..model import (MIL_KWARGS, build_model, encode_regions, parameter_counts)
from ..prepare_official import (ABMILX_COMMIT, EUPE_COMMIT, HERE, WEIGHT_REVISION,
                                WEIGHT_SHA256, WEIGHT_URL)
from ..train import code_commit, environment, write_json, write_predictions
from ..training_support.lock import training_lock
from ..training_support.performance import TrainingRuntime
from ..training_support.runtime_config import add_runtime_arguments, load_runtime_config
from .region_evidence import RegionEvidence
from .region_film import RegionFiLM

PROJECT_ROOT = HERE
PACKAGE_DIR = Path(__file__).resolve().parent
RUNS = PACKAGE_DIR / "runs"
PATCH_SIZE, HR_PER_REGION = 256, 4
HR_MODES = ("lr_hr", "hr")
INPUT_MODES = ("lr", *HR_MODES)
HR_KEY_MAP_FILE = PACKAGE_DIR / "hr_source_key_map.json"
TRAINABLE = ("downsample_layers.3", "stages.3")
CONFIG_KEYS = {"seed", "epochs", "input_mode", "encoder_lr", "mil_lr",
               "weight_decay", "precision", "augmentation", "hr_cache_roots", "region_cross_attention",
               "region_film", "region_evidence", "hr_per_region"}


def load_config(config, *, fast=False):
    config = load_runtime_config(config, fast=fast, recipe_keys=CONFIG_KEYS)
    hr_per_region = config.get("hr_per_region", HR_PER_REGION)
    if type(hr_per_region) is not int or hr_per_region not in (4, 6):
        raise ValueError("hr_per_region must be 4 or 6")
    enabled = config.get("region_cross_attention", False)
    if type(enabled) is not bool or (enabled and config["input_mode"] != "lr_hr"):
        raise ValueError("region_cross_attention must be a boolean and requires lr_hr when enabled")
    film = config.get("region_film", False)
    if type(film) is not bool or (film and (enabled or config["input_mode"] != "lr_hr")):
        raise ValueError("region_film requires a boolean and, when enabled, lr_hr without cross attention")
    evidence = config.get("region_evidence", False)
    if type(evidence) is not bool or (evidence and (enabled or film or config["input_mode"] != "lr_hr")):
        raise ValueError("region_evidence requires a boolean and, when enabled, lr_hr without other fusion")
    return config


def cache_key(path, key_map):
    path = getattr(path, "path", path)
    identity = "/".join(Path(path).parts[-3:])
    identity_hash = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return key_map[identity_hash]


def read_hr_cache(fold, samples, config, key_map, expected_sha=None):
    if len(key_map) != 6531:
        raise ValueError("HR source key map must cover all 6,531 Seed123 regions")
    roots = config["hr_cache_roots"]
    root = Path(roots[fold] if fold in roots else roots[str(fold)])
    index_path = root / "index.json"
    raw_index = index_path.read_bytes()
    digest = hashlib.sha256(raw_index).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Fold {fold} HR cache index changed after fitting")
    index = json.loads(raw_index)
    hr_per_region = config.get("hr_per_region", HR_PER_REGION)
    if (index["selector_fold"] != fold or index["k"] != hr_per_region
            or index["patch_size"] != PATCH_SIZE or index["scale"] != 16):
        raise ValueError(f"Fold {fold} HR cache metadata does not match the Seed123 cache")
    expected = {cache_key(path, key_map) for sample in samples.values() for path in sample["hr_paths"]}
    regions = index["regions"]
    if len(regions) != 6531 or set(regions) != expected:
        raise ValueError(f"Fold {fold} HR cache region keys differ from the original manifest")
    patch_dir = root / "patches"
    for records in regions.values():
        if len(records) != hr_per_region:
            raise ValueError(f"Fold {fold} HR cache must have {hr_per_region} crops per LR region")
        for record in records:
            if not (patch_dir / record["filename"]).is_file():
                raise FileNotFoundError(patch_dir / record["filename"])
    return root, index, digest


def load_hr(sample, cache_root, index, key_map, device, *, cache=None, index_sha256=None, executor=None):
    paths = []
    patch_dir = cache_root / "patches"
    if cache is not None and cache.limit_bytes and index_sha256 is None:
        raise ValueError("Cached HR reads require the validated index SHA-256")
    version = (index["selector_fold"], index_sha256) if index_sha256 is not None else None
    for i, source in enumerate(sample["hr_paths"]):
        records = index["regions"][cache_key(source, key_map)]
        params = getattr(sample["lr_paths"][i], "params", None)
        for record in records:
            path = patch_dir / record["filename"]
            paths.append(AugmentedPath(path, params) if params is not None else path)
    batch = load_images(paths, PATCH_SIZE, cache=cache, namespace="hr", version=version, executor=executor)
    return normalize(batch, RGB_MEAN, RGB_STD, inplace=True).to(device)


def load_inputs(sample, device, input_mode, cache_root, cache_index, key_map, *, runtime=None, index_sha256=None):
    read_lr = load_lr if runtime is None else partial(runtime.prepare, "lr", load_lr)
    read_hr = load_hr if runtime is None else partial(runtime.prepare, "hr", load_hr)
    lr = read_lr(sample, device) if input_mode != "hr" else None
    hr = (read_hr(sample, cache_root, cache_index, key_map, device, index_sha256=index_sha256)
          if input_mode in HR_MODES else None)
    return lr, hr


def build_partial_model(device, *, pretrained=True, region_cross_attention=False, region_film=False,
                        region_evidence=False):
    model = build_model(device, "last_stage", pretrained=pretrained)
    # The official EUPE readout LayerNorm is outside the last stage and downsampler.
    model["encoder"].norm.requires_grad_(False)
    if region_cross_attention:
        # Keep the baseline RNG sequence for slide shuffling and augmentation.
        with torch.random.fork_rng(devices=[]):
            attention = nn.MultiheadAttention(model["encoder"].embed_dim, MIL_KWARGS["n_heads"], batch_first=True)
        # Start from the G14 forward pass before learning the residual.
        nn.init.zeros_(attention.out_proj.weight)
        nn.init.zeros_(attention.out_proj.bias)
        model["region_cross_attention"] = attention.to(device)
    if region_film:
        with torch.random.fork_rng(devices=[]):
            model["region_film"] = RegionFiLM(model["encoder"].embed_dim).to(device)
    if region_evidence:
        with torch.random.fork_rng(devices=[]):
            model["region_evidence"] = RegionEvidence(model["encoder"].embed_dim).to(device)
    return model


def model_from_config(device, config, *, pretrained=True):
    return build_partial_model(device, pretrained=pretrained,
                               region_cross_attention=config.get("region_cross_attention", False),
                               region_film=config.get("region_film", False),
                               region_evidence=config.get("region_evidence", False))


def make_optimizer(model, config):
    mil_params = list(model["mil"].parameters())
    if "region_cross_attention" in model:
        mil_params.extend(model["region_cross_attention"].parameters())
    if "region_film" in model:
        mil_params.extend(model["region_film"].parameters())
    if "region_evidence" in model:
        mil_params.extend(model["region_evidence"].parameters())
    groups = [
        {"params": [p for p in model["encoder"].parameters() if p.requires_grad],
         "lr": config["encoder_lr"]},
        {"params": mil_params, "lr": config["mil_lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def forward_bag(model, lr_images, hr_images=None, *, hr_per_region=HR_PER_REGION,
                chunk_size=None, gradient_checkpointing=True):
    encode = partial(encode_regions, model["encoder"], chunk_size=chunk_size,
                     gradient_checkpointing=gradient_checkpointing)
    if lr_images is None:
        features = encode(hr_images)
    elif hr_images is None:
        features = encode(lr_images)
    else:
        lr_features = encode(lr_images).unsqueeze(1)
        hr_features = encode(hr_images).unflatten(0, (lr_features.shape[0], hr_per_region))
        if "region_cross_attention" in model:
            # Each row is one region. Its LR query sees only that region's HR crops.
            residual, _ = model["region_cross_attention"](lr_features, hr_features, hr_features, need_weights=False)
            lr_features = lr_features + residual
        if "region_film" in model:
            hr_features = model["region_film"](lr_features, hr_features)
        if "region_evidence" in model:
            lr_features = model["region_evidence"](lr_features, hr_features)
        features = torch.cat((lr_features, hr_features), dim=1).flatten(0, 1)
    return model["mil"](features.unsqueeze(0)), features.shape


def metrics(rows):
    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity, specificity = float(tp / (tp + fn)), float(tn / (tn + fp))
    return {
        "auc": float(roc_auc_score(labels, [row["prob_tumor"] for row in rows])),
        "acc": float((tp + tn) / len(rows)),
        "bacc": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def run_epoch(model, loader, device, config, cache_root=None, cache_index=None,
              key_map=None, optimizer=None, *, runtime=None, index_sha256=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum, predictions = 0.0, []
    with torch.set_grad_enabled(training):
        for sample in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            lr_images, hr_images = load_inputs(sample, device, config["input_mode"], cache_root, cache_index,
                                               key_map, runtime=runtime, index_sha256=index_sha256)
            target = torch.tensor([sample["label"]], device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=config["precision"] == "bf16"):
                logits, _ = forward_bag(model, lr_images, hr_images,
                                        hr_per_region=config.get("hr_per_region", HR_PER_REGION),
                                        chunk_size=config.get("encoder_chunk_size"),
                                        gradient_checkpointing=config.get("gradient_checkpointing", True))
            loss = criterion(logits.float(), target)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite CE for {sample['slide_id']}")
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.append({
                    "slide_id": sample["slide_id"], "label": sample["label"],
                    "prob_tumor": logits.float().softmax(dim=1)[0, 1].item(),
                    "prediction": logits.argmax(dim=1).item(),
                })
            loss_sum += value
    return loss_sum / len(loader), predictions


def fit_fold(fold, train_data, val_data, folder, device, config, cache_root, cache_index, key_map,
             runtime, index_sha256):
    folder.mkdir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = model_from_config(device, config)
    counts = parameter_counts(model)
    optimizer = make_optimizer(model, config)
    train = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_one_wsi)
    val = DataLoader(val_data, batch_size=1, collate_fn=collate_one_wsi)
    best, best_predictions = None, None
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            runtime.begin_epoch(optimizer)
            train_loss, _ = runtime.run_pass("train", run_epoch, model, train, device, config, cache_root,
                                             cache_index, key_map, optimizer, index_sha256=index_sha256)
            val_loss, predictions = runtime.run_pass("val", run_epoch, model, val, device, config, cache_root,
                                                     cache_index, key_map, index_sha256=index_sha256)
            record = {"fold": fold, "epoch": epoch, "train_loss": train_loss,
                      "val_loss": val_loss, "val": metrics(predictions)}
            if best is None or record["val"]["auc"] > best["val"]["auc"]:
                best, best_predictions = record, predictions
                temporary = folder / "best.pt.tmp"
                torch.save({"model": model.state_dict(), "fold": fold, "epoch": epoch,
                            "val_auc": record["val"]["auc"]}, temporary)
                temporary.replace(folder / "best.pt")
            record["performance"] = runtime.end_epoch(counts["model"])
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    write_predictions(folder / "best_val_predictions.csv", best_predictions)
    result = {"fold": fold, "best_epoch": best["epoch"], "best": best,
              "parameters": counts}
    write_json(folder / "fit_metrics.json", result)
    return result


def fit_run(args, folder):
    config = load_config(yaml.safe_load(args.config.read_text(encoding="utf-8-sig")),
                         fast=getattr(args, "fast_runtime", False))
    if config["epochs"] != 50 or config["input_mode"] not in INPUT_MODES:
        raise ValueError(f"Expected 50 epochs and an input mode in {INPUT_MODES}")
    if config["precision"] not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    device = torch.device(args.device)
    protocol = load_protocol()
    samples, provenance = load_data(protocol, args)
    hr_sources, hr_cache_data = {}, {}
    key_map, key_map_sha = {}, None
    if config["input_mode"] in HR_MODES:
        key_map_sha = hashlib.sha256(HR_KEY_MAP_FILE.read_bytes()).hexdigest()
        key_map = json.loads(HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
        for fold in FOLDS:
            root, index, digest = read_hr_cache(fold, samples, config, key_map)
            hr_sources[str(fold)] = {"path": str(root), "index_sha256": digest}
            hr_cache_data[fold] = (root, index, digest)
    run = {
        "name": args.run, "config": config, "folds": list(FOLDS), "data": provenance,
        "hr_cache": hr_sources,
        "hr_source_key_map_sha256": key_map_sha,
        "encoder_trainable": TRAINABLE,
        "readout_layer_norm_trainable": False,
        "code_commit": code_commit(),
        "environment": environment(device),
        "official_models": {
            "eupe_commit": EUPE_COMMIT, "eupe_weight_url": WEIGHT_URL,
            "eupe_weight_revision": WEIGHT_REVISION, "eupe_weight_sha256": WEIGHT_SHA256,
            "abmilx_commit": ABMILX_COMMIT, "abmilx_kwargs": MIL_KWARGS, "classes": 2,
        },
    }
    write_json(folder / "run.json", run)
    (folder / "config.yaml").write_text(args.config.read_text(encoding="utf-8-sig"), encoding="utf-8")
    results = []
    with TrainingRuntime(folder, "fit", device, config, TRAINABLE) as perf:
        for fold in FOLDS:
            with perf.fold(fold):
                train, val, _ = make_camil_datasets(protocol, samples, fold, augmentation=config["augmentation"])
                root, index, digest = hr_cache_data.get(fold, (None, None, None))
                print(f"[fold {fold}] input={config['input_mode']} train_wsis={len(train)} val_wsis={len(val)}", flush=True)
                results.append(fit_fold(fold, train, val, folder / f"fold_{fold}", device,
                                        config, root, index, key_map, perf, digest))
    write_json(folder / "fit_summary.json", results)


def test_fold(fit, test_data, fold_dir, device, config, runtime, hr_source, key_map):
    fold = fit["fold"]
    checkpoint = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["fold"], checkpoint["epoch"], checkpoint["val_auc"]) != (
            fold, fit["best_epoch"], fit["best"]["val"]["auc"]):
        raise ValueError(f"Fold {fold} checkpoint differs from best Val AUC record")
    model = model_from_config(device, config, pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    test = DataLoader(test_data, batch_size=1, collate_fn=collate_one_wsi)
    root, index, digest = hr_source
    runtime.begin_epoch()
    loss, predictions = runtime.run_pass("test", run_epoch, model, test, device, config, root, index, key_map,
                                         index_sha256=digest)
    result = {"fold": fold, "best_epoch": fit["best_epoch"], "val": fit["best"]["val"],
              "test_loss": loss, "test": metrics(predictions),
              "performance": runtime.end_epoch(parameter_counts(model)["model"])}
    write_predictions(fold_dir / "test_predictions.csv", predictions)
    write_json(fold_dir / "test_metrics.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def test_run(args, folder):
    fitted = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    config = load_config(run["config"])
    provenance = run["data"]
    if [row["fold"] for row in fitted] != run["folds"]:
        raise ValueError("Test requires all five fitted folds")
    protocol = load_protocol()
    samples, _ = load_data(protocol, args, recorded=provenance)
    key_map, key_map_sha = {}, None
    if config["input_mode"] in HR_MODES:
        key_map_sha = hashlib.sha256(HR_KEY_MAP_FILE.read_bytes()).hexdigest()
        if key_map_sha != run["hr_source_key_map_sha256"]:
            raise ValueError("HR source key map changed after fitting")
        key_map = json.loads(HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
    device = torch.device(args.device or run["environment"]["device"])
    results = []
    with TrainingRuntime(folder, "test", device, config, TRAINABLE) as perf:
        for fit in fitted:
            fold = fit["fold"]
            with perf.fold(fold):
                _, _, test_data = make_camil_datasets(protocol, samples, fold)
                hr_source = (read_hr_cache(fold, samples, config, key_map,
                                           run["hr_cache"][str(fold)]["index_sha256"])
                             if config["input_mode"] in HR_MODES else (None, None, None))
                results.append(test_fold(fit, test_data, folder / f"fold_{fold}", device, config, perf,
                                         hr_source, key_map))
    names = tuple(results[0]["test"])
    summary = {"folds": results,
               "mean": {name: mean(row["test"][name] for row in results) for name in names},
               "std": {name: stdev(row["test"][name] for row in results) for name in names}}
    write_json(folder / "test_summary.json", summary)
    print(json.dumps({"mean": summary["mean"], "std": summary["std"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    fit = phases.add_parser("fit")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--device", default="cuda:0")
    add_runtime_arguments(fit)
    test = phases.add_parser("test")
    test.add_argument("--device", help="default: use the device recorded by fit")
    for phase in (fit, test):
        add_data_arguments(phase)
        phase.add_argument("--run", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run) is None:
        parser.error("--run must use letters, digits, underscores, hyphens or dots")
    folder = RUNS / args.run
    with training_lock(PROJECT_ROOT):
        if args.phase == "fit":
            fit_run(args, folder)
        else:
            test_run(args, folder)


if __name__ == "__main__":
    main()
