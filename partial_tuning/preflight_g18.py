"""Check G17 parity and exercise real Train bags with a disposable G18 model."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import train as hr
from .train_hr_rank import RANK_WEIGHT, prepare_fit, rank_forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    hr.add_data_arguments(parser)
    args = parser.parse_args()
    args.run = "g18_preflight"
    device = torch.device(args.device)
    _, run, protocol, samples, caches, key_map, targets = prepare_fit(args)
    baseline = json.loads((args.reference / "run.json").read_text())
    current = json.loads(json.dumps(run))
    if current["config"] != dict(baseline["config"], region_film=True):
        raise ValueError("Expected only region_film to differ from G17")
    for key in ("folds", "hr_cache", "hr_source_key_map_sha256", "official_models", "rank_loss",
                "encoder_trainable", "readout_layer_norm_trainable"):
        if current[key] != baseline[key]:
            raise ValueError(f"G17 mismatch: {key}")
    for record in (current, baseline):
        record["data"] = {k: v["sha256"] for k, v in record["data"].items()}
    if current["data"] != baseline["data"]:
        raise ValueError("G17 data or split hashes changed")
    config = run["config"]
    torch.manual_seed(config["seed"])
    model = hr.model_from_config(device, config).train()
    optimizer = hr.make_optimizer(model, config)
    print("[preflight] parameters", hr.parameter_counts(model))
    for ranked in (False, True):
        n, fold, slide = max((samples[s]["n_regions"], f, s) for f in hr.FOLDS
                             for s in protocol.folds[f]["train"] if not ranked or s in targets[f])
        sample = samples[slide]
        root, index, _ = caches[fold]
        pairs = targets[fold].get(slide)
        if pairs is not None:
            pairs = tuple(torch.as_tensor(ids, device=device) for ids in pairs)
        print(f"[preflight] Train fold={fold} LR={n} HR={4*n} rank={pairs is not None}")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        lr, images = hr.load_inputs(sample, device, config["input_mode"], root, index, key_map)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, rank = rank_forward(model, images, pairs, config, lr_images=lr)
        loss = F.cross_entropy(logits.float(), torch.tensor([sample["label"]], device=device))
        if ranked and rank is None:
            raise RuntimeError("Missing Rank loss")
        if rank is not None:
            loss = loss + RANK_WEIGHT * rank
        loss.backward()
        weight = model["region_film"].affine.weight
        before = weight.detach().clone()
        if not torch.isfinite(loss) or not torch.isfinite(weight.grad).all():
            raise RuntimeError("Non-finite loss or FiLM gradient")
        optimizer.step()
        if torch.equal(before, weight) or not torch.isfinite(weight).all():
            raise RuntimeError("Invalid FiLM update")
        print(f"[preflight] loss={loss.item():.5f} peak_reserved={torch.cuda.max_memory_reserved(device)}")
        del lr, images, loss, logits, rank
    restored = hr.model_from_config(device, config, pretrained=False)
    restored.load_state_dict(model.state_dict(), strict=True)
    print("[preflight] G18 OK")


if __name__ == "__main__":
    main()
