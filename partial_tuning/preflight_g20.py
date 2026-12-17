"""Verify G6 parity and train one maximum-size WSI with RegionEvidence."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
import yaml

from . import train as hr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    hr.add_data_arguments(parser)
    args = parser.parse_args()
    baseline = json.loads((args.reference / "run.json").read_text())
    config = hr.load_config(yaml.safe_load(args.config.read_text()), fast=True)
    if json.loads(json.dumps(config)) != dict(baseline["config"], region_evidence=True):
        raise ValueError("G20 must differ from G6 only by region_evidence")
    protocol = hr.load_protocol()
    samples, provenance = hr.load_data(protocol, args)
    if {k: v["sha256"] for k, v in provenance.items()} != {
            k: v["sha256"] for k, v in baseline["data"].items()}:
        raise ValueError("G6 data or split hashes changed")
    key_map_bytes = hr.HR_KEY_MAP_FILE.read_bytes()
    if hashlib.sha256(key_map_bytes).hexdigest() != baseline["hr_source_key_map_sha256"]:
        raise ValueError("G6 HR key map changed")
    key_map = json.loads(key_map_bytes)
    for fold in hr.FOLDS:
        hr.read_hr_cache(fold, samples, config, key_map,
                         baseline["hr_cache"][str(fold)]["index_sha256"])
    n, fold, slide = max((samples[s]["n_regions"], f, s)
                         for f in hr.FOLDS for s in protocol.folds[f]["train"])
    root, index, _ = hr.read_hr_cache(fold, samples, config, key_map)
    device = torch.device(args.device)
    torch.manual_seed(config["seed"])
    model = hr.model_from_config(device, config).train()
    optimizer = hr.make_optimizer(model, config)
    print(f"[preflight] fold={fold} slide={slide} LR={n} HR={4*n}", flush=True)
    print("[preflight] parameters", hr.parameter_counts(model), flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    lr, images = hr.load_inputs(samples[slide], device, config["input_mode"], root, index, key_map)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, shape = hr.forward_bag(model, lr, images, gradient_checkpointing=False)
    if shape != (5*n, model["encoder"].embed_dim):
        raise ValueError(f"Unexpected MIL bag {shape}")
    loss = F.cross_entropy(logits.float(), torch.tensor([samples[slide]["label"]], device=device))
    loss.backward()
    weight = model["region_evidence"].project.weight
    before = weight.detach().clone()
    if not torch.isfinite(loss) or not torch.isfinite(weight.grad).all():
        raise RuntimeError("Non-finite loss or RegionEvidence gradient")
    optimizer.step()
    if torch.equal(before, weight) or not torch.isfinite(weight).all():
        raise RuntimeError("RegionEvidence did not update")
    restored = hr.model_from_config(device, config, pretrained=False)
    restored.load_state_dict(model.state_dict(), strict=True)
    print(f"[preflight] loss={loss.item():.5f} allocated={torch.cuda.max_memory_allocated(device)} "
          f"reserved={torch.cuda.max_memory_reserved(device)} OK", flush=True)


if __name__ == "__main__":
    main()
