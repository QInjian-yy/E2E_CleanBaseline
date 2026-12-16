"""Train a fold-specific EUPE LR lesion scorer and export Top4 or Top6 HR tiles."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms.functional import normalize, pil_to_tensor


from ..dataset import RGB_MEAN, RGB_STD, add_data_arguments, load_data, load_protocol
from ..partial_tuning.train import HR_KEY_MAP_FILE, cache_key
from ..prepare_official import EUPE_COMMIT, EUPE_DIR, HERE, WEIGHT_FILE, WEIGHT_SHA256, verify_weights
from ..train import code_commit
from ..training_support.lock import training_lock
from .crop_hr import crop_tiles

LR_SIDE = 512
HR_SIDE = 8192
PATCH_SIZE = 256
SCALE = HR_SIDE // LR_SIDE
GRID = HR_SIDE // PATCH_SIZE
FORMAT = "eupe-lr-lesion-v1"
TUMOR_GROUPS = {"_0", "_1", "tumor", "metastases"}
EXCLUSION_GROUPS = {"_2", "exclusion"}


@dataclass(frozen=True)
class Region:
    slide_id: str
    lr_path: Path
    hr_path: Path
    x: int
    y: int
    hr_downsample: float


def manifest_regions(samples, provenance):
    """Join each verified LR/HR pair to its Level 0 origin and native pyramid."""
    by_pair = {}
    for source in ("official_train", "official_test"):
        manifest = provenance[f"{source}_manifest"]
        root = Path(manifest["data_root"])
        report_path = Path(provenance[f"{source}_verification"]["path"])
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        downsamples = {entry["slide_id"]: entry["level_downsamples"]
                       for entry in report["slides"] if entry["pairs"]}
        with Path(manifest["path"]).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                slide_id = row["slide_id"]
                pyramid = downsamples[slide_id]
                hr_ds = pyramid[int(row["hr_level"])]
                lr_ds = pyramid[int(row["lr_level"])]
                if hr_ds <= 0 or lr_ds != hr_ds * SCALE or int(row["scale"]) != SCALE:
                    raise ValueError(f"Invalid paired pyramid scale for {slide_id}")
                lr_path = root / row["lr_path"]
                hr_path = root / row["hr_path"]
                by_pair[slide_id, lr_path, hr_path] = Region(
                    slide_id, lr_path, hr_path, int(row["x"]), int(row["y"]), hr_ds)
    return [by_pair[slide_id, Path(lr), Path(hr)]
            for slide_id, sample in samples.items()
            for lr, hr in zip(sample["lr_paths"], sample["hr_paths"], strict=True)]


def annotation_payloads(paths, wanted):
    """Read only XMLs whose slide IDs belong to the current training set."""
    for path in paths:
        if path.suffix.lower() == ".zip" and path.is_file():
            with ZipFile(path) as archive:
                for item in archive.infolist():
                    member = Path(item.filename)
                    if member.suffix.lower() == ".xml" and member.stem.lower() in wanted:
                        yield wanted[member.stem.lower()], archive.read(item)
        else:
            if not (path.is_dir() or path.is_file() and path.suffix.lower() == ".xml"):
                raise ValueError(f"Expected an XML file, directory or ZIP archive: {path}")
            for entry in path.rglob("*") if path.is_dir() else (path,):
                if entry.suffix.lower() == ".xml" and entry.stem.lower() in wanted and entry.is_file():
                    yield wanted[entry.stem.lower()], entry.read_bytes()


def tumor_geometry(payload, slide_id):
    import shapely

    root = ET.fromstring(payload)
    positive, excluded = [], []
    for annotation in root.findall("./Annotations/Annotation"):
        kind = annotation.get("Type", "").strip().lower()
        # CAMELYON XMLs can include ASAP point markers with no polygon area.
        if kind == "dot":
            continue
        group = annotation.get("PartOfGroup", "").strip().lower()
        if group not in TUMOR_GROUPS | EXCLUSION_GROUPS:
            raise ValueError(f"Unexpected CAMELYON XML group {group!r} for {slide_id}")
        coordinates = annotation.findall("./Coordinates/Coordinate")
        points = [(float(p.attrib["X"]), float(p.attrib["Y"]))
                  for p in sorted(coordinates, key=lambda p: int(p.attrib["Order"]))]
        name = annotation.get("Name", "")
        finite = np.isfinite(points).all()
        if not finite or (len(points) < 3 and kind not in ("", "polygon")):
            raise ValueError(f"Invalid CAMELYON XML polygon for {slide_id}: {name!r}, "
                             f"type={kind!r}, vertices={len(points)}, finite={finite}")
        if len(points) < 3:
            print(f"[selector XML] {slide_id}: skipped polygon {name!r} "
                  f"with {len(points)} vertices", flush=True)
            continue
        polygon = shapely.make_valid(shapely.Polygon(points))
        (positive if group in TUMOR_GROUPS else excluded).append(polygon)
    return shapely.union_all(positive).difference(shapely.union_all(excluded))


def read_training_lesions(paths, positive_ids):
    wanted = {slide_id.lower(): slide_id for slide_id in positive_ids}
    lesions, hashes = {}, {}
    for slide_id, payload in annotation_payloads(paths, wanted):
        digest = hashlib.sha256(payload).hexdigest()
        if slide_id in hashes:
            if hashes[slide_id] != digest:
                raise ValueError(f"Conflicting XML files for {slide_id}")
            continue
        hashes[slide_id] = digest
        geometry = tumor_geometry(payload, slide_id)
        if geometry.area > 0:
            lesions[slide_id] = geometry
        if len(hashes) % 10 == 0:
            print(f"[selector startup] Read {len(hashes)}/{len(positive_ids)} training XMLs", flush=True)
    return lesions, hashes


def lesion_grid_areas(region, lesion):
    import shapely

    step = PATCH_SIZE * region.hr_downsample
    side = GRID * step
    inside = lesion.intersection(shapely.box(region.x, region.y, region.x + side, region.y + side))
    if inside.area == 0:
        return np.zeros((GRID, GRID), dtype=np.float64)
    # Axis 0 is the row (Y), axis 1 is the column (X). XML coordinates are Level 0.
    offsets = np.arange(GRID) * step
    x, y = region.x + offsets[None, :], region.y + offsets[:, None]
    cells = shapely.box(x, y, x + step, y + step)
    return shapely.area(shapely.intersection(cells, inside))


def lesion_grid(region, lesion):
    return (lesion_grid_areas(region, lesion) > 0).astype(np.float32)


def training_targets(regions, train_ids, positive_ids, lesions, *, grid=lesion_grid):
    selected, labels = [], []
    for region in regions:
        if region.slide_id not in train_ids:
            continue
        if region.slide_id in positive_ids:
            if region.slide_id not in lesions:
                continue
            label = grid(region, lesions[region.slide_id])
        else:
            label = np.zeros((GRID, GRID), dtype=np.float32)
        selected.append(region)
        labels.append(label)
        if len(selected) % 250 == 0:
            print(f"[selector startup] Built grid labels for {len(selected)} Regions", flush=True)
    if not labels:
        raise ValueError("No annotated-positive or known-negative training Regions")
    return selected, torch.from_numpy(np.stack(labels)).unsqueeze(1)


def selector_split(regions, targets, samples):
    """Reserve 20% of the outer training groups for selector validation."""
    groups = {}
    for index, region in enumerate(regions):
        groups.setdefault(samples[region.slide_id]["group_id"], []).append(index)
    has_lesion = targets.flatten(1).any(dim=1).tolist()
    lesion_groups, other_groups = [], []
    for group, indices in sorted(groups.items()):
        (lesion_groups if any(has_lesion[i] for i in indices) else other_groups).append(group)
    if len(lesion_groups) < 2:
        raise ValueError("Selector train and validation need at least two training groups with lesion-bearing Regions")
    rng = random.Random(1)
    val_groups = set()
    for stratum in (lesion_groups, other_groups):
        rng.shuffle(stratum)
        if len(stratum) > 1:
            count = min(len(stratum) - 1, max(1, round(0.2 * len(stratum))))
            val_groups.update(stratum[:count])
    train_indices, val_indices = [], []
    for group, indices in groups.items():
        (val_indices if group in val_groups else train_indices).extend(indices)
    return train_indices, val_indices


class LRRegions(Dataset):
    def __init__(self, regions):
        self.regions = regions

    def __len__(self):
        return len(self.regions)

    def __getitem__(self, index):
        path = self.regions[index].lr_path
        with Image.open(path) as image:
            if image.size != (LR_SIDE, LR_SIDE):
                raise ValueError(f"Expected a native 512x512 LR image: {path}")
            rgb = pil_to_tensor(image.convert("RGB")).float().div_(255)
        return index, normalize(rgb, RGB_MEAN, RGB_STD)


class EUPESelector(nn.Module):
    """Score the native stride-16 ConvNeXt feature grid before global pooling."""

    def __init__(self, *, pretrained):
        super().__init__()
        encoder = torch.hub.load(str(EUPE_DIR), "eupe_convnext_tiny",
                                 source="local", pretrained=False)
        if pretrained:
            verify_weights()
            weights = torch.load(WEIGHT_FILE, map_location="cpu", weights_only=True)
            missing, extras = encoder.load_state_dict(weights, strict=False)
            if missing or len(extras) != 8 or any(
                    not key.startswith("projectors.heads.") for key in extras):
                raise ValueError(f"Unexpected EUPE weight keys: {missing=}, {extras=}")
        self.blocks = nn.ModuleList(
            nn.Sequential(downsample, stage)
            for downsample, stage in zip(encoder.downsample_layers[:3], encoder.stages[:3], strict=True)
        )
        self.blocks[:2].requires_grad_(False)
        self.head = nn.Conv2d(384, 1, 1)

    def forward(self, images):
        for block in self.blocks:
            images = block(images)
        return self.head(images)


def score(model, images, device):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(images.to(device)).float()


def train_selector(args, regions, samples, protocol, provenance):
    train_ids = set(protocol.folds[args.fold]["train"])
    positives = {slide_id for slide_id in train_ids if samples[slide_id]["label"] == 1}
    print(f"[selector startup] Reading XMLs for {len(positives)} training-positive WSIs", flush=True)
    lesions, xml_hashes = read_training_lesions(args.annotations, positives)
    print(f"[selector startup] Building grid labels for fold {args.fold} ({len(lesions)} usable XMLs)", flush=True)
    selected, targets = training_targets(regions, train_ids, positives, lesions)
    train_indices, val_indices = selector_split(selected, targets, samples)
    positive_count = int(targets[train_indices].sum())
    train_cells = len(train_indices) * GRID**2
    negative_count = train_cells - positive_count
    if not positive_count or not negative_count:
        raise ValueError("Training targets must have positive and negative grid cells; check XML alignment")
    print(f"[selector train] fold={args.fold} positive slides with usable XML={len(lesions)}/{len(positives)} "
          f"train_regions={len(train_indices)} val_regions={len(val_indices)} "
          f"train_positive_cells={positive_count}/{train_cells} "
          f"batch_size={args.batch_size}", flush=True)

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1)
    print(f"[selector startup] Initializing pretrained EUPE ConvNeXt-Tiny on {args.device}", flush=True)
    model = EUPESelector(pretrained=True).to(args.device)
    optimizer = torch.optim.AdamW([{"params": model.blocks[2].parameters(), "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": 1e-4}])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negative_count / positive_count, device=args.device))
    dataset = LRRegions(selected)
    train_batches = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    val_batches = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size)
    checkpoint_metadata = {
        "format": FORMAT, "fold": args.fold, "data_hashes": data_hashes(provenance), "xml_sha256": xml_hashes,
        "train_slide_ids": sorted({selected[i].slide_id for i in train_indices}),
        "val_slide_ids": sorted({selected[i].slide_id for i in val_indices}),
        "batch_size": args.batch_size, "encoder_lr": args.lr, "head_lr": 1e-4,
        "seed": 1, "eupe_commit": EUPE_COMMIT, "eupe_weight_sha256": WEIGHT_SHA256,
        "code_commit": code_commit(),
    }
    best_metric = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
        loss_sum = 0.0
        for indices, images in train_batches:
            optimizer.zero_grad(set_to_none=True)
            logits = score(model, images, args.device)
            loss = loss_fn(logits, targets[indices].to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite selector loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        val_loss, hit4, hit6, lesion_regions = validate_selector(model, val_batches, targets, loss_fn, args.device)
        print(f"[selector train] epoch={epoch}/{args.epochs} train_loss={loss_sum / len(train_indices):.6f} "
              f"val_loss={val_loss:.6f} val_hit@4={hit4}/{lesion_regions} ({hit4 / lesion_regions:.2%}) "
              f"val_hit@6={hit6}/{lesion_regions} ({hit6 / lesion_regions:.2%})", flush=True)
        if args.device.type == "cuda":
            print(f"[selector GPU] peak_allocated_bytes={torch.cuda.max_memory_allocated(args.device)}", flush=True)
        metric = (hit4, -val_loss)
        if best_metric is None or metric > best_metric:
            best_metric, best_epoch = metric, epoch
            checkpoint = dict(checkpoint_metadata, best_epoch=epoch, val_hit_at_4=hit4 / lesion_regions,
                              val_hit_at_6=hit6 / lesion_regions,
                              val_loss=val_loss, state_dict=model.state_dict())
            temporary = args.output / "selector.pt.part"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / "selector.pt")
        if epoch - best_epoch >= args.patience:
            print(f"[selector train] early stop at epoch={epoch}, best_epoch={best_epoch}", flush=True)
            break
    print(f"[selector train] best_epoch={best_epoch} checkpoint={args.output / 'selector.pt'}", flush=True)


@torch.inference_mode()
def validate_selector(model, batches, targets, loss_fn, device):
    model.eval()
    loss_sum, seen, hit4, hit6, lesion_regions = 0.0, 0, 0, 0, 0
    for indices, images in batches:
        logits = score(model, images, device)
        expected = targets[indices].to(device)
        choices, _ = top_k(logits, 6)
        labels = expected.flatten(1)
        selected = labels.gather(1, choices)
        hit4 += int(selected[:, :4].any(dim=1).sum())
        hit6 += int(selected.any(dim=1).sum())
        lesion_regions += int(labels.any(dim=1).sum())
        loss_sum += loss_fn(logits, expected).item() * len(indices)
        seen += len(indices)
    return loss_sum / seen, hit4, hit6, lesion_regions


def top_k(logits, k):
    # Stable ties use row-major grid order. Selected cells are disjoint.
    scores = logits.flatten(1)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite selector scores")
    indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return indices, scores.gather(1, indices)


def tile_records(region, indices, scores, key):
    records = []
    for rank, (index, score) in enumerate(zip(indices, scores, strict=True)):
        row, col = divmod(index, GRID)
        top, left = row * PATCH_SIZE, col * PATCH_SIZE
        downsample = region.hr_downsample
        records.append({"filename": f"{key}_{rank}.png", "box": [top, left, PATCH_SIZE, PATCH_SIZE],
                        "box_level0": [region.y + top * downsample, region.x + left * downsample,
                                       PATCH_SIZE * downsample, PATCH_SIZE * downsample],
                        "logit": score})
    return records


def data_hashes(provenance):
    return {key: record["sha256"] for key, record in provenance.items() if "sha256" in record}


def selection_plan(args, regions, protocol, provenance, *, model_factory=EUPESelector,
                   selector_format=FORMAT):
    key_map_bytes = HR_KEY_MAP_FILE.read_bytes()
    key_map = json.loads(key_map_bytes)
    keys = [cache_key(region.hr_path, key_map) for region in regions]
    if len(keys) != len(key_map) or len(set(keys)) != len(keys):
        raise ValueError("Expected exactly one cache key per Seed123 LR region")

    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if (checkpoint["format"] != selector_format or checkpoint["fold"] != args.fold
            or checkpoint["data_hashes"] != data_hashes(provenance)):
        raise ValueError("Selector checkpoint does not match this fold and data protocol")
    train_ids, val_ids = set(checkpoint["train_slide_ids"]), set(checkpoint["val_slide_ids"])
    outer_train = set(protocol.folds[args.fold]["train"])
    if (not train_ids or not val_ids or train_ids & val_ids
            or not (train_ids | val_ids) <= outer_train
            or not set(checkpoint["xml_sha256"]) <= outer_train):
        raise ValueError("Selector provenance must stay within this fold's outer Train set")
    model = model_factory(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()

    sources = ("official_train", "official_test")
    roots = {source: Path(provenance[f"{source}_manifest"]["data_root"]) for source in sources}
    manifests = {source: {
        "path": Path(provenance[f"{source}_manifest"]["path"]).relative_to(root).as_posix(),
        "sha256": provenance[f"{source}_manifest"]["sha256"],
    } for source, root in roots.items()}
    entries, paths = {}, {}
    batches = DataLoader(LRRegions(regions), batch_size=args.batch_size)
    with torch.inference_mode():
        for batch, (region_indices, images) in enumerate(batches, start=1):
            indices, scores = top_k(score(model, images, args.device), args.k)
            for n, tile_ids, values in zip(region_indices.tolist(), indices.tolist(), scores.tolist(), strict=True):
                region, key = regions[n], keys[n]
                source = protocol.slides[region.slide_id]["source"]
                paths[key] = [source, region.hr_path.relative_to(roots[source]).as_posix()]
                entries[key] = tile_records(region, tile_ids, values, key)
            if batch % 100 == 0 or batch == len(batches):
                print(f"[selector score] fold={args.fold} {len(entries)}/{len(regions)} Regions", flush=True)

    index = {"version": selector_format, "patch_size": PATCH_SIZE, "scale": SCALE, "k": args.k,
             "key_map_sha256": hashlib.sha256(key_map_bytes).hexdigest(),
             "num_regions": len(entries), "regions": entries,
             "selector_fold": args.fold, "selector_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
             "hr_patch_selection": selector_format}
    return {"index": index, "sources": manifests, "hr_paths": paths}


def build_cache(args, regions, protocol, provenance):
    missing_hr = [region.hr_path for region in regions if not region.hr_path.is_file()]
    if missing_hr:
        raise FileNotFoundError(f"{len(missing_hr)} original HR images missing; first: {missing_hr[0]}")
    plan = selection_plan(args, regions, protocol, provenance)
    patches = args.cache_dir / "patches"
    args.cache_dir.mkdir(parents=True, exist_ok=False)
    patches.mkdir()
    entries = plan["index"]["regions"]
    roots = {source: Path(provenance[f"{source}_manifest"]["data_root"]) for source in plan["sources"]}
    for key, (source, relative_path) in plan["hr_paths"].items():
        crop_tiles(roots[source] / relative_path,
                   {tuple(record["box"]): record["filename"] for record in entries[key]}, patches)
    write_new_json(args.cache_dir / "index.json", plan["index"])


def write_new_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train on the selected fold's training XMLs")
    cache = commands.add_parser("build-cache", help="Select and crop Top4 or Top6 HR tiles from LR scores")
    export = commands.add_parser("export-coordinates", help="Score LR and write a portable crop plan")
    for command in (train, cache, export):
        add_data_arguments(command)
        command.add_argument("--fold", type=int, choices=range(5), required=True)
        command.add_argument("--batch-size", type=int, default=8, help="LR512 Regions per batch")
        command.add_argument("--device", default="cuda:0")
    train.add_argument("--annotations", type=Path, nargs="+", required=True, help="XML files, directories or ZIPs")
    train.add_argument("--epochs", type=int, default=20, help="Maximum epochs")
    train.add_argument("--patience", type=int, default=4, help="Stop after this many epochs without validation improvement")
    train.add_argument("--lr", type=float, default=1e-5, help="EUPE stride-16 stage learning rate")
    train.add_argument("--output", type=Path, required=True, help="New directory for selector.pt")
    for command, default_k in ((cache, 4), (export, 6)):
        command.add_argument("--k", type=int, choices=(4, 6), default=default_k)
        command.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True, help="New JSON file")
    cache.add_argument("--cache-dir", type=Path, required=True, help="New directory for the HR pixel cache")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "train" and (min(args.epochs, args.patience) < 1 or not 0 < args.lr < float("inf")):
        parser.error("--epochs, --patience and --lr must be positive and finite")

    args.device = torch.device(args.device)
    with training_lock(HERE):
        protocol = load_protocol()
        samples, provenance = load_data(protocol, args)
        regions = manifest_regions(samples, provenance)
        if args.command == "train":
            train_selector(args, regions, samples, protocol, provenance)
        elif args.command == "build-cache":
            build_cache(args, regions, protocol, provenance)
        else:
            if args.output.exists():
                raise FileExistsError(args.output)
            write_new_json(args.output, selection_plan(args, regions, protocol, provenance))


if __name__ == "__main__":
    main()
