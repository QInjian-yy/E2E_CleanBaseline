"""Fit by validation AUC and evaluate the locked Seed123 outer test folds."""

import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, stdev
import subprocess
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from .data_support.camil_data import FOLDS, make_camil_datasets
from .data_support.wsi_data import collate_one_wsi
from .dataset import add_data_arguments, load_data, load_lr, load_protocol
from .model import MIL_KWARGS, build_model, forward_bag, parameter_counts
from .prepare_official import ABMILX_COMMIT, EUPE_COMMIT, HERE, WEIGHT_REVISION, WEIGHT_SHA256, WEIGHT_URL
from .training_support.lock import training_lock
from .training_support.performance import TrainingRuntime
from .training_support.runtime_config import add_runtime_arguments, load_runtime_config

CONFIG = HERE / "config.yaml"
CONFIG_KEYS = {"seed", "epochs", "encoder_trainable", "encoder_lr", "mil_lr",
               "weight_decay", "precision", "augmentation"}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_predictions(path, predictions):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


def code_commit():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def environment(device):
    packages = ("torch", "torchvision", "numpy", "Pillow", "PyYAML", "scikit-learn", "timm", "einops")
    return {
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in packages},
        "device": str(device),
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def make_optimizer(model, config):
    groups = [
        {"params": [p for p in model["encoder"].parameters() if p.requires_grad], "lr": config["encoder_lr"]},
        {"params": model["mil"].parameters(), "lr": config["mil_lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def run_epoch(model, loader, device, config, optimizer=None, *, runtime=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum, predictions = 0.0, []
    with torch.set_grad_enabled(training):
        for sample in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            images = (load_lr(sample, device) if runtime is None
                      else runtime.prepare("lr", load_lr, sample, device))
            target = torch.tensor([sample["label"]], device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
                logits = forward_bag(model, images, config.get("encoder_chunk_size"),
                                     gradient_checkpointing=config.get("gradient_checkpointing", True))
            loss = criterion(logits.float(), target)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite Cross Entropy for {sample['slide_id']}")
            if training:
                loss.backward()
                optimizer.step()
            else:
                logits = logits.float()
                predictions.append({
                    "slide_id": sample["slide_id"],
                    "label": sample["label"],
                    "prob_tumor": logits.softmax(dim=1)[0, 1].item(),
                    "prediction": logits.argmax(dim=1).item(),
                })
            loss_sum += value
    return loss_sum / len(loader), predictions


def scores(rows):
    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn))
    specificity = float(tn / (tn + fp))
    return {
        "auc": float(roc_auc_score(labels, [row["prob_tumor"] for row in rows])),
        "acc": float((tp + tn) / len(rows)),
        "bacc": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def fit_fold(fold, train_data, val_data, folder, device, config, runtime):
    folder.mkdir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = build_model(device, config["encoder_trainable"])
    counts = parameter_counts(model)
    optimizer = make_optimizer(model, config)
    train = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_one_wsi)
    val = DataLoader(val_data, batch_size=1, collate_fn=collate_one_wsi)

    best, best_predictions = None, None
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            runtime.begin_epoch(optimizer)
            train_loss, _ = runtime.run_pass("train", run_epoch, model, train, device, config, optimizer)
            val_loss, predictions = runtime.run_pass("val", run_epoch, model, val, device, config)
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val": scores(predictions)}
            if best is None or record["val"]["auc"] > best["val"]["auc"]:
                best, best_predictions = record, predictions
                temporary = folder / "best.pt.tmp"
                torch.save({"model": model.state_dict(), "fold": fold, "epoch": epoch,
                            "val_auc": record["val"]["auc"]}, temporary)
                temporary.replace(folder / "best.pt")
            record["performance"] = runtime.end_epoch(counts["model"])
            line = json.dumps({"fold": fold, **record}, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    write_predictions(folder / "best_val_predictions.csv", best_predictions)
    return {"fold": fold, "best": best, "feature_dim": model["encoder"].embed_dim, "parameters": counts}


def fit_run(args, folder):
    config = load_runtime_config(yaml.safe_load(args.config.read_text(encoding="utf-8-sig")),
                                 fast=getattr(args, "fast_runtime", False), recipe_keys=CONFIG_KEYS)
    if config["epochs"] < 1:
        raise ValueError("epochs must be positive")
    if config["precision"] not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    device = torch.device(args.device)
    runtime = environment(device)
    protocol = load_protocol()
    samples, provenance = load_data(protocol, args)
    folds = FOLDS if args.fold is None else (args.fold,)
    folder.mkdir(parents=True)
    write_json(folder / "run.json", {
        "config": config,
        "folds": list(folds),
        "data": provenance,
        "code_commit": code_commit(),
        "official_models": {
            "eupe_commit": EUPE_COMMIT, "eupe_weight_url": WEIGHT_URL,
            "eupe_weight_revision": WEIGHT_REVISION, "eupe_weight_sha256": WEIGHT_SHA256,
            "abmilx_commit": ABMILX_COMMIT, "abmilx_kwargs": MIL_KWARGS, "classes": 2,
        },
        "environment": runtime,
    })
    results = []
    with TrainingRuntime(folder, "fit", device, config, config["encoder_trainable"]) as perf:
        for fold in folds:
            with perf.fold(fold):
                train, val, _ = make_camil_datasets(protocol, samples, fold, augmentation=config["augmentation"])
                results.append(fit_fold(fold, train, val, folder / f"fold_{fold}", device, config, perf))
    write_json(folder / "fit_summary.json", results)


def test_fold(fit, test_data, fold_dir, device, config, runtime):
    fold, best = fit["fold"], fit["best"]
    model = build_model(device, config["encoder_trainable"], pretrained=False)
    checkpoint = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["fold"], checkpoint["epoch"], checkpoint["val_auc"]) != (fold, best["epoch"], best["val"]["auc"]):
        raise ValueError(f"Fold {fold} checkpoint does not match its best validation record")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    test = DataLoader(test_data, batch_size=1, collate_fn=collate_one_wsi)
    runtime.begin_epoch()
    loss, predictions = runtime.run_pass("test", run_epoch, model, test, device, config)
    result = {"fold": fold, "best_epoch": best["epoch"], "val": best["val"],
              "test_loss": loss, "test": scores(predictions),
              "performance": runtime.end_epoch(parameter_counts(model)["model"])}
    write_predictions(fold_dir / "test_predictions.csv", predictions)
    write_json(fold_dir / "test_metrics.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def test_run(args, folder):
    fitted = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    config = load_runtime_config(run["config"], recipe_keys=CONFIG_KEYS)
    data = run["data"]
    device = torch.device(args.device or run["environment"]["device"])
    protocol = load_protocol()
    samples, _ = load_data(protocol, args, recorded=data)
    if [record["fold"] for record in fitted] != run["folds"]:
        raise ValueError("Test must use the completed folds recorded by fit")

    results = []
    with TrainingRuntime(folder, "test", device, config, config["encoder_trainable"]) as perf:
        for record in fitted:
            fold = record["fold"]
            with perf.fold(fold):
                _, _, test_data = make_camil_datasets(protocol, samples, fold)
                results.append(test_fold(record, test_data, folder / f"fold_{fold}", device, config, perf))

    summary = {"folds": results, "environment": environment(device)}
    if len(results) == len(FOLDS):
        values = {name: [result["test"][name] for result in results] for name in results[0]["test"]}
        summary["mean"] = {name: mean(metric) for name, metric in values.items()}
        summary["std"] = {name: stdev(metric) for name, metric in values.items()}
        print(json.dumps({"mean": summary["mean"], "std": summary["std"]}), flush=True)
    write_json(folder / "test_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    fit = phases.add_parser("fit", help="train and select checkpoints by validation AUC")
    fit.add_argument("--fold", type=int, choices=FOLDS, help="default: fit all five folds")
    fit.add_argument("--config", type=Path, default=CONFIG)
    fit.add_argument("--device", default="cuda:0")
    add_runtime_arguments(fit)
    test = phases.add_parser("test", help="evaluate the saved validation-best checkpoints")
    test.add_argument("--device", help="default: use the device recorded by fit")
    for phase in (fit, test):
        add_data_arguments(phase)
        phase.add_argument("--run", required=True, help="run name under E2E_CleanBaseline/runs")
    args = parser.parse_args()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run) is None:
        parser.error("--run must be a name using letters, digits, underscores, hyphens or dots")
    folder = HERE / "runs" / args.run
    with training_lock(HERE):
        if args.phase == "fit":
            if folder.exists():
                parser.error(f"run already exists: {folder}")
            fit_run(args, folder)
        else:
            if not (folder / "fit_summary.json").is_file():
                parser.error(f"fit must finish first: {folder}")
            test_run(args, folder)


if __name__ == "__main__":
    main()
