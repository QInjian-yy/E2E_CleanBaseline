"""Fit and evaluate HR or LR+HR bags with XML ranking supervision on HR instances."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from zipfile import ZipFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from . import train as hr

RANK_WEIGHT = 0.1
RANK_MARGIN = 1.0


def rank_forward(model, images, pairs, config, *, lr_images=None):
    hr_per_region = config.get("hr_per_region", hr.HR_PER_REGION)

    def forward():
        return hr.forward_bag(model, lr_images, images, hr_per_region=hr_per_region,
                              chunk_size=config["encoder_chunk_size"],
                              gradient_checkpointing=config["gradient_checkpointing"])

    if pairs is None:
        return forward()[0], None
    captured = []
    with model["mil"].attn_plus_fn.register_forward_hook(lambda _m, _i, output: captured.append(output)):
        logits, (instances, _) = forward()
    raw, = captured
    if raw.shape != (1, model["mil"].n_heads, instances, 1):
        raise ValueError(f"Unexpected Attention Plus shape {tuple(raw.shape)}")
    scores = raw[0, :, :, 0].float().mean(dim=0)
    if lr_images is not None:
        # Drop each region's LR token before indexing the HR pairs.
        scores = scores.reshape(-1, hr_per_region + 1)[:, 1:].reshape(-1)
    positive, negative = pairs
    difference = scores[positive, None] - scores[negative][None, :]
    return logits, F.softplus(RANK_MARGIN - difference).mean()


def train_epoch(model, loader, device, config, root, index, key_map, targets, optimizer, *,
                runtime, index_sha256):
    model.train()
    loss_sum = ce_sum = rank_sum = 0.0
    rank_wsis = 0
    for sample in loader:
        optimizer.zero_grad(set_to_none=True)
        lr_images, images = hr.load_inputs(sample, device, config["input_mode"], root, index, key_map,
                                           runtime=runtime, index_sha256=index_sha256)
        label = torch.tensor([sample["label"]], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
            logits, rank = rank_forward(model, images, targets.get(sample["slide_id"]), config,
                                        lr_images=lr_images)
        ce = F.cross_entropy(logits.float(), label)
        loss = ce if rank is None else ce + RANK_WEIGHT * rank
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite training loss for {sample['slide_id']}")
        loss.backward()
        optimizer.step()
        loss_sum += value
        ce_sum += ce.item()
        if rank is not None:
            rank_wsis += 1
            rank_sum += rank.item()
    return {"train_loss": loss_sum / len(loader), "train_ce": ce_sum / len(loader),
            "train_rank_loss": rank_sum / rank_wsis if rank_wsis else None, "train_rank_wsis": rank_wsis}


def fit_fold(fold, train, val, folder, device, config, cache, key_map, targets, runtime):
    folder.mkdir()
    root, index, digest = cache
    targets = {slide: tuple(torch.as_tensor(ids, device=device) for ids in pair)
               for slide, pair in targets.items()}
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = hr.model_from_config(device, config)
    counts = hr.parameter_counts(model)
    optimizer = hr.make_optimizer(model, config)
    train_loader = DataLoader(train, batch_size=1, shuffle=True, collate_fn=hr.collate_one_wsi)
    val_loader = DataLoader(val, batch_size=1, collate_fn=hr.collate_one_wsi)
    best, best_predictions = None, None
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            runtime.begin_epoch(optimizer)
            train_metrics = runtime.run_pass("train", train_epoch, model, train_loader, device, config,
                                             root, index, key_map, targets, optimizer, index_sha256=digest)
            val_loss, predictions = runtime.run_pass("val", hr.run_epoch, model, val_loader, device, config,
                                                     root, index, key_map, index_sha256=digest)
            record = {"fold": fold, "epoch": epoch, **train_metrics,
                      "val_loss": val_loss, "val": hr.metrics(predictions)}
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
    hr.write_predictions(folder / "best_val_predictions.csv", best_predictions)
    result = {"fold": fold, "best_epoch": best["epoch"], "best": best, "parameters": counts}
    hr.write_json(folder / "fit_metrics.json", result)
    return result


def prepare_fit(args):
    from .hr_rank_labels import MIN_TUMOR_FRACTION, shapely, train_targets

    config_text = args.config.read_text(encoding="utf-8-sig")
    config = hr.load_config(yaml.safe_load(config_text), fast=True)
    if config["input_mode"] not in hr.HR_MODES or config["epochs"] != 50 or config["precision"] != "bf16":
        raise ValueError("HR RankLoss requires a 50-epoch BF16 recipe with HR inputs")
    protocol = hr.load_protocol()
    samples, provenance = hr.load_data(protocol, args)
    key_map_bytes = hr.HR_KEY_MAP_FILE.read_bytes()
    key_map = json.loads(key_map_bytes)
    caches, hr_sources, targets, reports = {}, {}, {}, {}
    with ZipFile(args.annotations) as annotations:
        for fold in hr.FOLDS:
            root, index, digest = caches[fold] = hr.read_hr_cache(fold, samples, config, key_map)
            hr_sources[str(fold)] = {"path": str(root), "index_sha256": digest}
            train_samples = [samples[slide] for slide in protocol.folds[fold]["train"]]
            targets[fold], reports[str(fold)] = train_targets(train_samples, index, key_map, annotations)
            if not targets[fold]:
                raise ValueError(f"Fold {fold} has no usable XML positive/negative crop pairs")
            print(f"[rank] fold={fold} " + json.dumps({
                key: value for key, value in reports[str(fold)].items() if key != "train_xml_sha256"
            }), flush=True)
    device = torch.device(args.device)
    run = {
        "name": args.run, "config": config, "folds": list(hr.FOLDS), "data": provenance,
        "hr_cache": hr_sources, "hr_source_key_map_sha256": hashlib.sha256(key_map_bytes).hexdigest(),
        "encoder_trainable": hr.TRAINABLE, "readout_layer_norm_trainable": False,
        "code_commit": hr.code_commit(), "environment": hr.environment(device),
        "official_models": {
            "eupe_commit": hr.EUPE_COMMIT, "eupe_weight_url": hr.WEIGHT_URL,
            "eupe_weight_revision": hr.WEIGHT_REVISION, "eupe_weight_sha256": hr.WEIGHT_SHA256,
            "abmilx_commit": hr.ABMILX_COMMIT, "abmilx_kwargs": hr.MIL_KWARGS, "classes": 2,
        },
        "rank_loss": {
            "weight": RANK_WEIGHT, "margin": RANK_MARGIN, "positive_min_fraction": MIN_TUMOR_FRACTION,
            "attention": "mean over heads after Attention Plus and before softmax",
            "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
            "geometry_version": shapely.__version__, "fold_train_supervision": reports,
        },
    }
    return config_text, run, protocol, samples, caches, key_map, targets


def fit_run(args, folder):
    if folder.exists():
        raise FileExistsError(folder)
    config_text, run, protocol, samples, caches, key_map, targets = prepare_fit(args)
    config = run["config"]
    device = torch.device(args.device)
    folder.mkdir(parents=True)
    hr.write_json(folder / "run.json", run)
    (folder / "config.yaml").write_text(config_text, encoding="utf-8")
    results = []
    with hr.TrainingRuntime(folder, "fit", device, config, hr.TRAINABLE) as runtime:
        for fold in hr.FOLDS:
            with runtime.fold(fold):
                train, val, _ = hr.make_camil_datasets(protocol, samples, fold, augmentation=config["augmentation"])
                print(f"[fold {fold}] input={config['input_mode']} train_wsis={len(train)} "
                      f"rank_wsis={len(targets[fold])}", flush=True)
                results.append(fit_fold(fold, train, val, folder / f"fold_{fold}", device, config,
                                        caches[fold], key_map, targets[fold], runtime))
    hr.write_json(folder / "fit_summary.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    fit = phases.add_parser("fit")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--annotations", type=Path, required=True, help="CAMELYON16 ZIP with slide_id.xml entries")
    fit.add_argument("--device", default="cuda:0")
    test = phases.add_parser("test")
    test.add_argument("--device", help="default: use the device recorded by fit")
    for phase in (fit, test):
        hr.add_data_arguments(phase)
        phase.add_argument("--run", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run) is None:
        parser.error("--run must use letters, digits, underscores, hyphens or dots")
    folder = hr.RUNS / args.run
    with hr.training_lock(hr.PROJECT_ROOT):
        if args.phase == "fit":
            fit_run(args, folder)
        else:
            hr.test_run(args, folder)


if __name__ == "__main__":
    main()
