"""Run the C selector preflight against the actual data before formal training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader, Subset

from .diagnose import OLD_PATHS, plan_entries, region_metrics
from .selector import (FORMAT, ImageNetSelector, fold_labels, make_optimizer, shared, soft_grid,
                       train_batch, weight_metadata, weighted_loss)


def smoke_geometry():
    region = shared.Region("synthetic", Path("LR"), Path("HR"), 100, 200, 2.0)
    positive = shapely.box(100, 200, 100 + 512, 200 + 512)
    exclusion = shapely.box(100, 200, 100 + 256, 200 + 512)
    target = soft_grid(region, positive.difference(exclusion))
    assert target.shape == (32, 32) and target[0, 0] == 0.5 and np.count_nonzero(target) == 1
    logits = torch.zeros(1, 1, 32, 32)
    positions, scores = shared.top_k(logits, 6)
    assert positions[0].tolist() == list(range(6))
    records = shared.tile_records(region, positions[0].tolist(), scores[0].tolist(), "synthetic")
    metrics, covered = region_metrics(positive.difference(exclusion), records[:4])
    assert metrics["effective_hr"] == 1 and metrics["retention"] == 1 and covered.area == 131072


def smoke_test(context, args, config):
    smoke_geometry()
    weights = weight_metadata()
    print(f"[C smoke] {json.dumps(weights)}", flush=True)
    for fold in range(5):
        previous_path = args.reference / "top6_plans" / f"fold_{fold}.json"
        old_path = args.reference.parent / OLD_PATHS[fold]
        plan_entries(json.loads(previous_path.read_text(encoding="utf-8")), context, fold, 6)
        plan_entries(json.loads(old_path.read_text(encoding="utf-8")), context, fold, 4)
        prepared = fold_labels(context, args, fold)
        if fold == 0:
            regions, targets, train, val, metadata, _ = prepared

    torch.manual_seed(config["seed"])
    model = ImageNetSelector(pretrained=True).to(args.device).train()
    expected_shapes = ((96, 128, 128), (192, 64, 64), (384, 32, 32))
    selected = [next(i for i in train if targets[i].any())]
    selected.extend(i for i in train if i != selected[0])
    batches = DataLoader(Subset(shared.LRRegions(regions), selected[:config["batch_size"]]),
                         batch_size=config["batch_size"])
    indices, images = next(iter(batches))
    means = images[0].mean((1, 2))
    assert torch.isfinite(means).all()
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        features = images[:1].to(args.device)
        for stage, expected in enumerate(expected_shapes):
            features = model.features[2 * stage:2 * stage + 2](features)
            assert tuple(features.shape[1:]) == expected
        assert model.head(features).shape == (1, 1, 32, 32)
        assert model.head(features).dtype == torch.bfloat16
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == name.startswith(("features.4.", "features.5.", "head."))

    loss, mass = weighted_loss(targets, train, args.device)
    optimizer = make_optimizer(model, config)
    torch.cuda.reset_peak_memory_stats(args.device)
    value = train_batch(model, images, targets[indices], loss, optimizer, args.device)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name
    print(json.dumps({"smoke_loss": value, **mass, "gpu_peak_bytes": torch.cuda.max_memory_allocated(args.device),
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "total_parameters": sum(p.numel() for p in model.parameters())}), flush=True)

    # Exercise checkpoint restore through the real exporter on one native Region.
    # The temporary key map and smoke-updated checkpoint are isolated from all production paths.
    all_regions, _, protocol, provenance = context
    sample = all_regions[0]
    old_map = json.loads(shared.HR_KEY_MAP_FILE.read_text(encoding="utf-8"))
    key = shared.cache_key(sample.hr_path, old_map)
    sparse_map = {name: value for name, value in old_map.items() if value == key}
    assert len(sparse_map) == 1
    with TemporaryDirectory(prefix="c_selector_smoke_") as temp:
        path = Path(temp)
        checkpoint = path / "selector.pt"
        key_map = path / "keys.json"
        key_map.write_text(json.dumps(sparse_map), encoding="utf-8")
        torch.save(dict(metadata, state_dict=model.cpu().state_dict()), checkpoint)
        export_args = SimpleNamespace(checkpoint=checkpoint, fold=0, device=args.device, k=6, batch_size=1)
        with patch.object(shared, "HR_KEY_MAP_FILE", key_map):
            plan = shared.selection_plan(export_args, [sample], protocol, provenance,
                                         model_factory=ImageNetSelector, selector_format=FORMAT)
            plan_entries(plan, ([sample], None, protocol, provenance), 0, 6)
    print("[C smoke] BF16, geometry, exact EUPE splits, old plans and C checkpoint export passed", flush=True)
