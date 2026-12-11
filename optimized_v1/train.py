"""Train the unchanged EUPE + ABMILX model with the Seed123 v1 recipe."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import precision_score
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from ..data_support.camil_data import FOLDS, make_camil_datasets
from ..data_support.wsi_data import collate_one_wsi
from ..dataset import add_data_arguments, load_data, load_lr, load_protocol
from ..model import MIL_KWARGS, build_model, forward_bag, parameter_counts
from ..prepare_official import ABMILX_COMMIT, EUPE_COMMIT, WEIGHT_REVISION, WEIGHT_SHA256, WEIGHT_URL
from ..train import code_commit, environment, scores, write_json
from ..training_support.lock import training_lock
from ..training_support.performance import TrainingRuntime
from ..training_support.runtime_config import add_runtime_arguments, load_runtime_config

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
RUNS = HERE / "runs"
CONFIG_KEYS = {"seed", "epochs", "min_epochs", "early_stopping_patience", "early_stopping_min_delta",
               "encoder_lr", "head_lr", "weight_decay", "label_smoothing", "plateau", "precision", "augmentation"}
TRAINABLE = ("downsample_layers.3", "stages.3")


def build_optimized_model(device, *, pretrained=True):
    model = build_model(device, "last_stage", pretrained=pretrained)
    # The official readout LayerNorm is outside the last stage and downsampler.
    model["encoder"].norm.requires_grad_(False)
    return model


def balanced_class_weights(train_samples):
    counts = Counter(sample["label"] for sample in train_samples)
    if not counts[0] or not counts[1]:
        raise ValueError("Balanced loss requires both classes in the training split")
    class_counts = [counts[0], counts[1]]
    weights = [sum(class_counts) / (2 * count) for count in class_counts]
    return class_counts, [weight / mean(weights) for weight in weights]


def make_optimizer(model, config):
    groups = []
    for name, module, lr in (("encoder", model["encoder"], config["encoder_lr"]),
                             ("head", model["mil"], config["head_lr"])):
        trainable = [p for p in module.parameters() if p.requires_grad]
        for decay in (True, False):
            params = [p for p in trainable if (p.ndim > 1) == decay]
            if params:
                groups.append({"params": params, "lr": lr,
                               "weight_decay": config["weight_decay"] if decay else 0.0,
                               "name": f"{name}_{'decay' if decay else 'no_decay'}"})
    grouped = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if set(grouped) != expected or len(grouped) != len(expected):
        raise RuntimeError("Optimizer groups omit or duplicate trainable parameters")
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def make_scheduler(optimizer, config):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **config["plateau"])


def early_stopping_status(epoch, auc, reference_auc, stale, config):
    if epoch < config["min_epochs"]:
        return reference_auc, stale
    if auc > reference_auc + config["early_stopping_min_delta"]:
        return auc, 0
    return reference_auc, stale + 1


def run_epoch(model, loader, device, config, criterion, optimizer=None, *, runtime=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, predictions = 0.0, []
    with torch.set_grad_enabled(training):
        for sample in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            images = (load_lr(sample, device) if runtime is None
                      else runtime.prepare("lr", load_lr, sample, device))
            label = torch.tensor([sample["label"]], device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
                logits = forward_bag(model, images, config.get("encoder_chunk_size"),
                                     gradient_checkpointing=config.get("gradient_checkpointing", True))
            loss = criterion(logits.float(), label)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite Cross Entropy for {sample['slide_id']}")
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.append({"slide_id": sample["slide_id"], "label": sample["label"],
                                    "prob_tumor": logits.float().softmax(dim=1)[0, 1].item()})
            loss_sum += value
    return loss_sum / len(loader), predictions


def balanced_threshold(val_predictions):
    # Same candidates and tie order as the historical balanced_threshold.
    labels = np.array([row["label"] for row in val_predictions])
    probabilities = np.array([row["prob_tumor"] for row in val_predictions], dtype=np.float64)
    unique = np.unique(probabilities)
    candidates = {0.0, 0.5, 1.0}
    candidates.update((unique[:-1] + unique[1:]) / 2.0)
    positives = labels == 1

    def threshold_key(threshold):
        decision = probabilities >= threshold
        sensitivity = decision[positives].mean()
        specificity = (~decision[~positives]).mean()
        return (0.5 * (sensitivity + specificity), min(sensitivity, specificity), -abs(threshold - 0.5))

    return float(max(sorted(candidates), key=threshold_key))


def metrics_at(predictions, threshold):
    rows = [dict(row, prediction=int(row["prob_tumor"] >= threshold)) for row in predictions]
    result = scores(rows)
    result["precision"] = float(precision_score([row["label"] for row in rows],
                                                [row["prediction"] for row in rows], zero_division=0))
    return result


def write_predictions(path, predictions, threshold):
    fields = ("slide_id", "label", "prob_tumor", "prediction_fixed_0_5", "prediction_dynamic")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in predictions:
            probability = row["prob_tumor"]
            writer.writerow(dict(row, prediction_fixed_0_5=int(probability >= 0.5),
                                 prediction_dynamic=int(probability >= threshold)))


def fit_fold(fold, train_data, val_data, folder, device, config, runtime):
    folder.mkdir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = build_optimized_model(device)
    parameters = parameter_counts(model)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)
    counts, weights = balanced_class_weights(train_data.samples)
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    train_ce = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=config["label_smoothing"])
    eval_ce = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    train = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_one_wsi)
    val = DataLoader(val_data, batch_size=1, collate_fn=collate_one_wsi)

    print(f"[fold {fold}] train class counts={counts} weights={weights}", flush=True)
    best, best_predictions = None, None
    reference_auc, stale = -math.inf, 0
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            runtime.begin_epoch(optimizer)
            rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
            train_loss, _ = runtime.run_pass("train", run_epoch, model, train, device, config, train_ce, optimizer)
            val_loss, predictions = runtime.run_pass("val", run_epoch, model, val, device, config, eval_ce)
            val_metrics = metrics_at(predictions, 0.5)
            auc = val_metrics["auc"]
            scheduler.step(val_loss)
            reference_auc, stale = early_stopping_status(epoch, auc, reference_auc, stale, config)
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                      "val": val_metrics, "lr": rates,
                      "next_lr": {group["name"]: group["lr"] for group in optimizer.param_groups},
                      "early_stop_stale_epochs": stale}
            if best is None or auc > best["val"]["auc"]:
                best, best_predictions = record, predictions
                temporary = folder / "best.pt.tmp"
                torch.save({"model": model.state_dict(), "fold": fold, "epoch": epoch, "val_auc": auc}, temporary)
                temporary.replace(folder / "best.pt")
            record["performance"] = runtime.end_epoch(parameters["model"])
            line = json.dumps({"fold": fold, **record}, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if stale >= config["early_stopping_patience"]:
                print(f"[fold {fold}] early stopping at epoch {epoch}; best epoch {best['epoch']}", flush=True)
                break

    threshold = balanced_threshold(best_predictions)
    result = {"fold": fold, "best_epoch": best["epoch"], "epochs_ran": epoch,
              "early_stopped": stale >= config["early_stopping_patience"],
              "parameters": parameters, "train_class_counts": counts, "class_weights": weights,
              "val_auc": best["val"]["auc"], "val_loss": best["val_loss"],
              "decision_threshold": threshold,
              "val": {"fixed_0_5": best["val"], "dynamic": metrics_at(best_predictions, threshold)}}
    write_predictions(folder / "best_val_predictions.csv", best_predictions, threshold)
    write_json(folder / "fit_metrics.json", result)
    return result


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
    folder.mkdir(parents=True)
    write_json(folder / "run.json", {
        "experiment": "eupe_abmilx_optimized_v1", "config": config, "folds": list(FOLDS), "data": provenance,
        "code_commit": code_commit(),
        "official_models": {"eupe_commit": EUPE_COMMIT, "eupe_weight_url": WEIGHT_URL,
                            "eupe_weight_revision": WEIGHT_REVISION, "eupe_weight_sha256": WEIGHT_SHA256,
                            "abmilx_commit": ABMILX_COMMIT, "abmilx_kwargs": MIL_KWARGS, "classes": 2},
        "encoder_trainable": TRAINABLE, "readout_layer_norm_trainable": False,
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "decay_ndim_gt": 1},
        "loss": {"type": "cross_entropy", "class_weight": "balanced_train_only", "reduction": "mean"},
        "scheduler_monitor": "val_loss", "checkpoint_monitor": "val_auc", "environment": runtime,
    })
    print(f"[data] {len(samples)} WSI, {sum(s['n_regions'] for s in samples.values())} LR regions", flush=True)
    result = []
    with TrainingRuntime(folder, "fit", device, config, TRAINABLE) as perf:
        for fold in FOLDS:
            with perf.fold(fold):
                train, val, _ = make_camil_datasets(protocol, samples, fold, augmentation=config["augmentation"])
                result.append(fit_fold(fold, train, val, folder / f"fold_{fold}", device, config, perf))
    write_json(folder / "fit_summary.json", result)


def test_fold(test_data, folder, device, config, fit, runtime):
    model = build_optimized_model(device, pretrained=False)
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if (saved["fold"], saved["epoch"], saved["val_auc"]) != (fit["fold"], fit["best_epoch"], fit["val_auc"]):
        raise ValueError("Checkpoint does not match its best validation record")
    model.load_state_dict(saved["model"], strict=True)
    del saved
    test = DataLoader(test_data, batch_size=1, collate_fn=collate_one_wsi)
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    runtime.begin_epoch()
    loss, predictions = runtime.run_pass("test", run_epoch, model, test, device, config, criterion)
    threshold = fit["decision_threshold"]
    result = {**fit, "test_loss": loss,
              "test": {"fixed_0_5": metrics_at(predictions, 0.5), "dynamic": metrics_at(predictions, threshold)},
              "performance": runtime.end_epoch(parameter_counts(model)["model"])}
    write_predictions(folder / "test_predictions.csv", predictions, threshold)
    write_json(folder / "test_metrics.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def test_run(args, folder):
    fitted = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    config = load_runtime_config(run["config"], recipe_keys=CONFIG_KEYS)
    data = run["data"]
    device = torch.device(run["environment"]["device"])
    protocol = load_protocol()
    samples, _ = load_data(protocol, args, recorded=data)
    if [fit["fold"] for fit in fitted] != run["folds"] or tuple(run["folds"]) != FOLDS:
        raise ValueError("Test requires the completed five folds from fit")

    results = []
    with TrainingRuntime(folder, "test", device, config, TRAINABLE) as perf:
        for fit in fitted:
            fold = fit["fold"]
            with perf.fold(fold):
                _, _, test = make_camil_datasets(protocol, samples, fold)
                results.append(test_fold(test, folder / f"fold_{fold}", device, config, fit, perf))
    summary = {"folds": results, "environment": environment(device),
               "val_auc": {"mean": mean(r["val_auc"] for r in results), "std": stdev(r["val_auc"] for r in results)}}
    for name, reduce in (("mean", mean), ("std", stdev)):
        summary[name] = {}
        for mode, values in results[0]["test"].items():
            summary[name][mode] = {metric: reduce(r["test"][mode][metric] for r in results) for metric in values}
    write_json(folder / "test_summary.json", summary)
    print(json.dumps({"val_auc": summary["val_auc"], "mean": summary["mean"], "std": summary["std"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    fit = phases.add_parser("fit", help="train all five folds using validation results")
    fit.add_argument("--config", type=Path, default=CONFIG)
    fit.add_argument("--device", default="cuda:0")
    add_runtime_arguments(fit)
    test = phases.add_parser("test", help="evaluate after all five fits have finished")
    for phase in (fit, test):
        add_data_arguments(phase)
        phase.add_argument("run", help="run name under optimized_v1/runs")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run) is None:
        parser.error("run must be a directory name")
    folder = RUNS / args.run
    with training_lock(HERE.parent):
        if args.phase == "fit":
            if folder.exists():
                parser.error(f"run already exists: {folder}")
            fit_run(args, folder)
        else:
            if not (folder / "fit_summary.json").is_file():
                parser.error(f"all five fits must finish first: {folder}")
            test_run(args, folder)


if __name__ == "__main__":
    main()
