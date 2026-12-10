"""Compare partial EUPE fine-tuning and cached LR/HR inputs with official ABMILX."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
from statistics import mean, stdev

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms.functional import normalize, to_tensor
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score

from ..data_support.augmentation import apply_transform
from ..data_support.camil_data import FOLDS, make_camil_datasets
from ..data_support.wsi_data import collate_one_wsi
from ..dataset import RGB_MEAN, RGB_STD, add_data_arguments, load_data, load_lr, load_protocol
from ..model import (MIL_KWARGS, build_model, encode_regions, parameter_counts)
from ..prepare_official import (ABMILX_COMMIT, EUPE_COMMIT, HERE, WEIGHT_REVISION,
                                WEIGHT_SHA256, WEIGHT_URL)
from ..train import environment

PROJECT_ROOT = HERE
PACKAGE_DIR = Path(__file__).resolve().parent
RUNS = PACKAGE_DIR / "runs"
PATCH_SIZE, HR_PER_REGION = 256, 4
HR_KEY_MAP_FILE = PACKAGE_DIR / "hr_source_key_map.json"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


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
    digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Fold {fold} HR cache index changed after fitting")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if (index["selector_fold"] != fold or index["k"] != HR_PER_REGION
            or index["patch_size"] != PATCH_SIZE or index["scale"] != 16):
        raise ValueError(f"Fold {fold} HR cache metadata does not match the Seed123 cache")
    expected = {cache_key(path, key_map) for sample in samples.values() for path in sample["hr_paths"]}
    regions = index["regions"]
    if len(regions) != 6531 or set(regions) != expected:
        raise ValueError(f"Fold {fold} HR cache region keys differ from the original manifest")
    patch_dir = root / "patches"
    for records in regions.values():
        if len(records) != HR_PER_REGION:
            raise ValueError(f"Fold {fold} HR cache must have four crops per LR region")
        for record in records:
            if not (patch_dir / record["filename"]).is_file():
                raise FileNotFoundError(patch_dir / record["filename"])
    return root, index, digest


def load_hr(sample, cache_root, index, key_map, device):
    images = []
    patch_dir = cache_root / "patches"
    for i, source in enumerate(sample["hr_paths"]):
        records = index["regions"][cache_key(source, key_map)]
        params = getattr(sample["lr_paths"][i], "params", None)
        for record in records:
            with Image.open(patch_dir / record["filename"]) as image:
                image = image.convert("RGB")
                if params is not None:
                    image = apply_transform(image, params)
                if image.size != (PATCH_SIZE, PATCH_SIZE):
                    raise ValueError(f"Expected 256x256 HR crop: {record['filename']}")
                images.append(to_tensor(image))
    batch = torch.stack(images)
    return normalize(batch, RGB_MEAN, RGB_STD, inplace=True).to(device)


def build_partial_model(device, *, pretrained=True):
    model = build_model(device, "last_stage", pretrained=pretrained)
    # The official EUPE readout LayerNorm is outside the last stage and downsampler.
    model["encoder"].norm.requires_grad_(False)
    return model


def make_optimizer(model, config):
    groups = [
        {"params": [p for p in model["encoder"].parameters() if p.requires_grad],
         "lr": config["encoder_lr"]},
        {"params": model["mil"].parameters(), "lr": config["mil_lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def forward_bag(model, lr_images, hr_images=None):
    lr_features = encode_regions(model["encoder"], lr_images, None)
    if hr_images is None:
        features = lr_features
    else:
        hr_features = encode_regions(model["encoder"], hr_images, None)
        hr_features = hr_features.reshape(lr_features.shape[0], HR_PER_REGION, -1)
        features = torch.cat((lr_features.unsqueeze(1), hr_features), dim=1).flatten(0, 1)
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
              key_map=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum, predictions = 0.0, []
    with torch.set_grad_enabled(training):
        for sample in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            lr_images = load_lr(sample, device)
            hr_images = (load_hr(sample, cache_root, cache_index, key_map, device)
                         if config["input_mode"] == "lr_hr" else None)
            target = torch.tensor([sample["label"]], device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=config["precision"] == "bf16"):
                logits, shape = forward_bag(model, lr_images, hr_images)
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


def write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_fold(fold, train_data, val_data, folder, device, config, cache_root, cache_index, key_map):
    folder.mkdir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = build_partial_model(device)
    counts = parameter_counts(model)
    optimizer = make_optimizer(model, config)
    train = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_one_wsi)
    val = DataLoader(val_data, batch_size=1, collate_fn=collate_one_wsi)
    best, best_predictions = None, None
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            train_loss, _ = run_epoch(model, train, device, config, cache_root, cache_index,
                                      key_map, optimizer)
            val_loss, predictions = run_epoch(model, val, device, config, cache_root, cache_index, key_map)
            record = {"fold": fold, "epoch": epoch, "train_loss": train_loss,
                      "val_loss": val_loss, "val": metrics(predictions)}
            if best is None or record["val"]["auc"] > best["val"]["auc"]:
                best, best_predictions = record, predictions
                temporary = folder / "best.pt.tmp"
                torch.save({"model": model.state_dict(), "fold": fold, "epoch": epoch,
                            "val_auc": record["val"]["auc"]}, temporary)
                temporary.replace(folder / "best.pt")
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
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if config["epochs"] != 50 or config["input_mode"] not in ("lr", "lr_hr"):
        raise ValueError("This four-run comparison uses fixed 50 epochs and lr or lr_hr input")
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
    if config["input_mode"] == "lr_hr":
        key_map_sha = hashlib.sha256(HR_KEY_MAP_FILE.read_bytes()).hexdigest()
        key_map = json.loads(HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
        for fold in FOLDS:
            root, index, digest = read_hr_cache(fold, samples, config, key_map)
            hr_sources[str(fold)] = {"path": str(root), "index_sha256": digest}
            hr_cache_data[fold] = (root, index)
    run = {
        "name": args.run, "config": config, "folds": list(FOLDS), "data": provenance,
        "hr_cache": hr_sources,
        "hr_source_key_map_sha256": key_map_sha,
        "encoder_trainable": ["downsample_layers.3", "stages.3"],
        "readout_layer_norm_trainable": False,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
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
    for fold in FOLDS:
        train, val, _ = make_camil_datasets(protocol, samples, fold, augmentation=config["augmentation"])
        if config["input_mode"] == "lr_hr":
            root, index = hr_cache_data[fold]
        else:
            root, index = None, None
        print(f"[fold {fold}] input={config['input_mode']} train_wsis={len(train)} val_wsis={len(val)}", flush=True)
        results.append(fit_fold(fold, train, val, folder / f"fold_{fold}", device,
                                 config, root, index, key_map))
    write_json(folder / "fit_summary.json", results)


def test_run(args, folder):
    fitted = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    config, provenance = run["config"], run["data"]
    if [row["fold"] for row in fitted] != run["folds"]:
        raise ValueError("Test requires all five fitted folds")
    protocol = load_protocol()
    samples, _ = load_data(protocol, args, recorded=provenance)
    key_map, key_map_sha = {}, None
    if config["input_mode"] == "lr_hr":
        key_map_sha = hashlib.sha256(HR_KEY_MAP_FILE.read_bytes()).hexdigest()
        if key_map_sha != run["hr_source_key_map_sha256"]:
            raise ValueError("HR source key map changed after fitting")
        key_map = json.loads(HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
    device = torch.device(args.device or "cuda:0")
    model = build_partial_model(device, pretrained=False)
    results = []
    for fit in fitted:
        fold = fit["fold"]
        checkpoint = torch.load(folder / f"fold_{fold}" / "best.pt", map_location="cpu", weights_only=True)
        if (checkpoint["fold"], checkpoint["epoch"], checkpoint["val_auc"]) != (
                fold, fit["best_epoch"], fit["best"]["val"]["auc"]):
            raise ValueError(f"Fold {fold} checkpoint differs from best Val AUC record")
        model.load_state_dict(checkpoint["model"], strict=True)
        _, _, test_data = make_camil_datasets(protocol, samples, fold)
        test = DataLoader(test_data, batch_size=1, collate_fn=collate_one_wsi)
        if config["input_mode"] == "lr_hr":
            root, index, _ = read_hr_cache(fold, samples, config, key_map,
                                           run["hr_cache"][str(fold)]["index_sha256"])
        else:
            root, index = None, None
        loss, predictions = run_epoch(model, test, device, config, root, index, key_map)
        result = {"fold": fold, "best_epoch": fit["best_epoch"], "val": fit["best"]["val"],
                  "test_loss": loss, "test": metrics(predictions)}
        write_predictions(folder / f"fold_{fold}" / "test_predictions.csv", predictions)
        write_json(folder / f"fold_{fold}" / "test_metrics.json", result)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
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
    test = phases.add_parser("test")
    test.add_argument("--device", default="cuda:0")
    for phase in (fit, test):
        add_data_arguments(phase)
        phase.add_argument("--run", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run) is None:
        parser.error("--run must use letters, digits, underscores, hyphens or dots")
    folder = RUNS / args.run
    if args.phase == "fit":
        fit_run(args, folder)
    else:
        test_run(args, folder)


if __name__ == "__main__":
    main()
