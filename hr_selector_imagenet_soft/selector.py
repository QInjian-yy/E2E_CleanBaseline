"""Train, verify or export the independent C-group HR selector."""

import argparse
from codecs import encode
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic
from xml.etree.ElementTree import ParseError

import numpy as np
import shapely
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
import yaml

from ..dataset import RGB_MEAN, RGB_STD, add_data_arguments, load_data, load_protocol
from ..hr_selector import selector as shared
from ..prepare_official import HERE
from ..train import code_commit
from ..training_support.lock import training_lock

FORMAT = "imagenet-convnext-tiny-lesion-area-v1"
CONFIG = Path(__file__).with_name("config.yaml")
WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
MIN_FRACTION = 0.05


def digest(path):
    # Python 3.10 has no hashlib.file_digest.
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def weight_metadata():
    cache = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]
    if not cache.is_file():
        WEIGHTS.get_state_dict(progress=True, check_hash=True)
    checksum = digest(cache)
    expected_prefix = cache.stem.rsplit("-", 1)[-1]
    if not checksum.startswith(expected_prefix):
        raise ValueError(f"ImageNet weight SHA256 mismatch for {cache}")
    transforms = WEIGHTS.transforms()
    if tuple(transforms.mean) != RGB_MEAN or tuple(transforms.std) != RGB_STD:
        raise ValueError("Native LR normalization differs from ImageNet normalization")
    return {"name": WEIGHTS.name, "source": WEIGHTS.url, "sha256": checksum}


class ImageNetSelector(nn.Module):
    def __init__(self, *, pretrained):
        super().__init__()
        encoder = convnext_tiny(weights=WEIGHTS if pretrained else None)
        self.features = encoder.features[:6]
        self.features[:4].requires_grad_(False)
        self.head = nn.Conv2d(384, 1, 1)

    def train(self, mode=True):
        super().train(mode)
        self.features[:4].eval()
        return self

    def forward(self, images):
        return self.head(self.features(images))


def soft_grid(region, lesion):
    area = (shared.PATCH_SIZE * region.hr_downsample) ** 2
    fractions = shared.lesion_grid_areas(region, lesion) / area
    if not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1 + 1e-10)):
        raise ValueError(f"Invalid lesion fractions: {region.slide_id} {region.lr_path.name}")
    return np.minimum(fractions, 1).astype(np.float32)


def fold_labels(context, args, fold):
    regions, samples, protocol, provenance = context
    outer_train = set(protocol.folds[fold]["train"])
    positives = {slide for slide in outer_train if samples[slide]["label"] == 1}
    wanted = {slide.lower(): slide for slide in positives}
    lesions, xml_hashes = {}, {}
    for slide, payload in shared.annotation_payloads([args.annotations], wanted):
        checksum = sha256(payload).hexdigest()
        if slide in xml_hashes:
            if xml_hashes[slide] != checksum:
                raise ValueError(f"Conflicting XML files for {slide}")
            continue
        xml_hashes[slide] = checksum
        try:
            geometry = shared.tumor_geometry(payload, slide)
        except (ParseError, ValueError, KeyError, shapely.errors.GEOSException) as exc:
            print(f"[C fold {fold}] skipping invalid XML for {slide}: {exc}", flush=True)
            continue
        if geometry.area > 0:
            lesions[slide] = geometry

    selected, targets = shared.training_targets(regions, outer_train, positives, lesions, grid=soft_grid)
    checkpoint_path = args.reference / f"fold_{fold}" / "selector.pt"
    reference = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    hashes = shared.data_hashes(provenance)
    if (reference["format"], reference["fold"], reference["data_hashes"],
            reference["xml_sha256"]) != (shared.FORMAT, fold, hashes, xml_hashes):
        raise ValueError(f"EUPE reference provenance differs for fold {fold}")
    train_indices, val_indices = shared.selector_split(selected, targets, samples)
    metadata = {"fold": fold, "format": FORMAT, "data_hashes": hashes, "xml_sha256": xml_hashes,
                "reference_checkpoint_sha256": digest(checkpoint_path),
                "missing_xml_wsis": len(positives - xml_hashes.keys()),
                "unusable_xml_wsis": len(xml_hashes.keys() - lesions.keys()),
                "train_regions": len(train_indices), "val_regions": len(val_indices)}
    for name, indices in (("train", train_indices), ("val", val_indices)):
        key = f"{name}_slide_ids"
        metadata[key] = sorted({selected[index].slide_id for index in indices})
        if metadata[key] != sorted(reference[key]):
            raise ValueError(f"Soft-grid split differs from EUPE {key} for fold {fold}")
    print(f"[C fold {fold}] EUPE split verified: Train/Val Regions "
          f"{len(train_indices)}/{len(val_indices)}, missing/invalid XML "
          f"{metadata['missing_xml_wsis']}/{metadata['unusable_xml_wsis']}", flush=True)
    return selected, targets, train_indices, val_indices, metadata, lesions


def weighted_loss(targets, train_indices, device):
    train = targets[train_indices]
    positive = train.sum(dtype=torch.float64).item()
    negative = train.numel() - positive
    if not math.isfinite(positive) or min(positive, negative) <= 0:
        raise ValueError("Internal Train lacks valid positive and negative target mass")
    weight = negative / positive
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device)), {
        "positive_mass": positive, "negative_mass": negative, "pos_weight": weight}


def make_optimizer(model, config):
    return torch.optim.AdamW([
        {"params": model.features[4:].parameters(), "lr": config["encoder_lr"]},
        {"params": model.head.parameters(), "lr": config["head_lr"]},
    ], weight_decay=config["weight_decay"])


def train_batch(model, images, expected, loss_fn, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    logits = shared.score(model, images, device)
    loss = loss_fn(logits, expected.to(device))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite weighted BCE during selector training")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.inference_mode()
def validate(model, batches, regions, targets, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    seen = 0
    metrics = defaultdict(float)
    hit_slides = defaultdict(set)
    lesion_slides = set()
    eligible_regions = 0
    for indices, images in batches:
        logits = shared.score(model, images, device)
        expected = targets[indices].to(device)
        choices, _ = shared.top_k(logits, 6)
        loss_sum += loss_fn(logits, expected).item() * len(indices)
        seen += len(indices)
        labels = targets[indices].flatten(1).numpy()
        chosen = np.take_along_axis(labels, choices.cpu().numpy(), axis=1)
        for index, label, selected in zip(indices.tolist(), labels, chosen, strict=True):
            total = label.sum(dtype=np.float64)
            if total <= 0:
                continue
            eligible_regions += 1
            slide = regions[index].slide_id
            lesion_slides.add(slide)
            for k in (4, 6):
                tiles = selected[:k]
                if (tiles > 0).any():
                    metrics[f"hit_at_{k}"] += 1
                    hit_slides[k].add(slide)
                metrics[f"hit_5pct_at_{k}"] += int((tiles >= MIN_FRACTION).any())
                metrics[f"purity_at_{k}"] += float(tiles.mean(dtype=np.float64))
                metrics[f"region_retention_at_{k}"] += float(tiles.sum(dtype=np.float64) / total)
    if not eligible_regions or not math.isfinite(loss_sum):
        raise FloatingPointError("Invalid validation loss or no lesion-bearing validation Regions")
    return {"val_loss": loss_sum / seen, "val_lesion_regions": eligible_regions,
            "val_lesion_wsis": len(lesion_slides),
            **{f"val_{name}_at_{k}": metrics[f"{name}_at_{k}"] / eligible_regions
               for k in (4, 6) for name in ("hit", "hit_5pct", "purity", "region_retention")},
            **{f"val_wsi_hit_at_{k}": len(hit_slides[k]) / len(lesion_slides) for k in (4, 6)}}


def train_fold(context, args, config):
    regions, targets, train, val, metadata, _ = fold_labels(context, args, args.fold)
    model_info = weight_metadata()
    torch.manual_seed(config["seed"])
    model = ImageNetSelector(pretrained=True).to(args.device)
    optimizer = make_optimizer(model, config)
    loss_fn, mass = weighted_loss(targets, train, args.device)
    metadata.update(mass, pretrained=model_info, code_commit=code_commit(), config=config)
    dataset = shared.LRRegions(regions)
    train_batches = DataLoader(Subset(dataset, train), batch_size=config["batch_size"], shuffle=True)
    val_batches = DataLoader(Subset(dataset, val), batch_size=config["batch_size"])
    output = args.run / f"fold_{args.fold}"
    output.mkdir()
    shared.write_new_json(output / "provenance.json", metadata)
    print(f"[C fold {args.fold}] {json.dumps(mass)}", flush=True)
    best = None
    checkpoint = output / "selector.pt"
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            start = monotonic()
            model.train()
            torch.cuda.reset_peak_memory_stats(args.device)
            total_loss = 0.0
            for indices, images in train_batches:
                batch_loss = train_batch(model, images, targets[indices], loss_fn, optimizer, args.device)
                total_loss += batch_loss * len(indices)
            train_seconds = monotonic() - start
            row = validate(model, val_batches, regions, targets, loss_fn, args.device)
            row.update(epoch=epoch, train_loss=total_loss / len(train), train_seconds=train_seconds,
                       epoch_seconds=monotonic() - start,
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
            line = json.dumps(row, allow_nan=False)
            print(f"[C fold {args.fold}] {line}", flush=True)
            log.write(line + "\n")
            log.flush()
            metric = (row["val_hit_at_4"], -row["val_loss"])
            if best is None or metric > (best["val_hit_at_4"], -best["val_loss"]):
                best = row
                temporary = output / "selector.pt.part"
                torch.save(dict(metadata, best_epoch=epoch, **row, state_dict=model.state_dict()), temporary)
                temporary.replace(checkpoint)
            if epoch - best["epoch"] >= config["patience"]:
                break
    shared.write_new_json(output / "summary.json",
                          dict(metadata, epochs_completed=epoch, best_epoch=best["epoch"],
                               best=best, checkpoint_sha256=digest(checkpoint)))
    print(f"[C fold {args.fold}] completed {epoch} epochs, best epoch {best['epoch']}", flush=True)


def export_fold(context, args):
    regions, _, protocol, provenance = context
    fold_dir = args.run / f"fold_{args.fold}"
    args.checkpoint = fold_dir / "selector.pt"
    summary = json.loads((fold_dir / "summary.json").read_text(encoding="utf-8"))
    if digest(args.checkpoint) != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash changed for fold {args.fold}")
    args.k = 6
    output = args.run / "top6_plans" / f"fold_{args.fold}.json"
    if output.exists():
        raise FileExistsError(output)
    # The initial C run serialized validation ratios as float64 NumPy scalars.
    # PyTorch 2.4 exposes the allowlist functions but lacks the context manager.
    serialization = torch.serialization
    previous = list(serialization.get_safe_globals())
    serialization.add_safe_globals([encode, np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))])
    try:
        plan = shared.selection_plan(args, regions, protocol, provenance,
                                     model_factory=ImageNetSelector, selector_format=FORMAT)
    finally:
        serialization.clear_safe_globals()
        serialization.add_safe_globals(previous)
    from .diagnose import plan_entries
    plan_entries(plan, context, args.fold, 6)
    shared.write_new_json(output, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "export", "smoke"))
    add_data_arguments(parser)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32, help="Coordinate inference batch size")
    args = parser.parse_args()
    if args.command != "smoke" and (args.fold is None or args.run is None):
        parser.error("train and export require --fold and --run")
    if args.command != "export" and args.annotations is None:
        parser.error("train and smoke require --annotations")
    args.device = torch.device(args.device)
    if args.device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires CUDA with BF16")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with training_lock(HERE):
        protocol = load_protocol()
        samples, provenance = load_data(protocol, args)
        regions = shared.manifest_regions(samples, provenance)
        if len(samples) != 393 or len(regions) != 6531:
            raise ValueError("Expected Seed123's 393 WSIs and 6531 Regions")
        context = regions, samples, protocol, provenance
        if args.command == "train":
            train_fold(context, args, config)
        elif args.command == "export":
            export_fold(context, args)
        else:
            from .smoke import smoke_test
            smoke_test(context, args, config)


if __name__ == "__main__":
    main()
