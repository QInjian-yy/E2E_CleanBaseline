"""Paired five-fold lesion coverage for ResNet18, EUPE, and the C selector."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import shapely

from ..dataset import add_data_arguments, load_data, load_protocol
from ..hr_selector import selector as shared
from .selector import FORMAT, MIN_FRACTION, digest, fold_labels

METHODS = {"resnet4": "ResNet18 Top4", "eupe4": "EUPE Top4", "eupe6": "EUPE Top6",
           "c4": "ImageNet 软标签 Top4", "c6": "ImageNet 软标签 Top6"}
OLD_PATHS = (
    "lr_lesion_top4_fold0_20261125_204759/index.json",
    *(f"s123_scaleproj_lrselect_folds1to4_20261126_150313/fold_{i}/index.json" for i in range(1, 5)),
)


def plan_entries(plan, context, fold, k):
    regions, _, protocol, provenance = context
    index = plan.get("index", plan)
    key_map = json.loads(shared.HR_KEY_MAP_FILE.read_bytes())
    by_key = {shared.cache_key(region.hr_path, key_map): region for region in regions}
    entries = index["regions"]
    if (index["selector_fold"], index["k"], index["scale"], index["patch_size"],
            index["num_regions"]) != (fold, k, shared.SCALE, shared.PATCH_SIZE, len(regions)):
        raise ValueError(f"Incorrect coordinate metadata for fold {fold}")
    if by_key.keys() != entries.keys() or len(by_key) != len(regions):
        raise ValueError(f"Incomplete or duplicate coordinates for fold {fold}")
    if "index" in plan:
        if (set(plan["hr_paths"]) != set(by_key)
                or index["key_map_sha256"] != digest(shared.HR_KEY_MAP_FILE)):
            raise ValueError(f"Key map mismatch for fold {fold}")
        for source in ("official_train", "official_test"):
            entry = provenance[f"{source}_manifest"]
            manifest = plan["sources"][source]
            if (manifest["sha256"] != entry["sha256"]
                    or manifest["path"] != Path(entry["path"]).relative_to(entry["data_root"]).as_posix()):
                raise ValueError(f"Manifest mismatch for {source}, fold {fold}")
    for key, records in entries.items():
        region = by_key[key]
        if "index" in plan:
            source = protocol.slides[region.slide_id]["source"]
            root = provenance[f"{source}_manifest"]["data_root"]
            if plan["hr_paths"][key] != [source, region.hr_path.relative_to(root).as_posix()]:
                raise ValueError(f"HR path mismatch for fold {fold}, Region {key}")
        if len(records) != k or len({tuple(record["box"]) for record in records}) != k:
            raise ValueError(f"Expected {k} unique positions for fold {fold}, Region {key}")
        previous = None
        for record in records:
            top, left, h, w = record["box"]
            ds = region.hr_downsample
            patch = shared.PATCH_SIZE
            if ((h, w) != (patch, patch)
                    or any(not 0 <= offset <= shared.HR_SIDE - patch or offset % patch
                           for offset in (top, left))
                    or record["box_level0"] != [region.y + top * ds, region.x + left * ds, h * ds, w * ds]
                    or not math.isfinite(record["logit"])):
                raise ValueError(f"Invalid grid box or logit for fold {fold}, Region {key}")
            order = (-record["logit"], top, left)
            if index["version"] == FORMAT and previous is not None and order < previous:
                raise ValueError(f"Unstable Top6 order for fold {fold}, Region {key}")
            previous = order
    return entries


def read_indexes(context, args, fold):
    paths = (args.cache_root / OLD_PATHS[fold],
             args.reference / "top6_plans" / f"fold_{fold}.json",
             args.run / "top6_plans" / f"fold_{fold}.json")
    checkpoints = (args.reference / f"fold_{fold}" / "selector.pt",
                   args.run / f"fold_{fold}" / "selector.pt")
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for plan, checkpoint, format_name in zip(inputs[1:], checkpoints, (shared.FORMAT, FORMAT), strict=True):
        index = plan["index"]
        if index["version"] != format_name or index["selector_sha256"] != digest(checkpoint):
            raise ValueError(f"Coordinate plan checkpoint mismatch: {checkpoint}")
    entries = [plan_entries(plan, context, fold, k) for plan, k in zip(inputs, (4, 6, 6), strict=True)]
    return entries, {method: digest(path) for method, path in zip(("resnet", "eupe", "c"), paths, strict=True)}


def tile_geometry(record):
    y, x, h, w = record["box_level0"]
    return shapely.box(x, y, x + w, y + h)


def region_metrics(lesion_in_region, records):
    tiles = [tile_geometry(record) for record in records]
    selected_lesion = shapely.intersection(tiles, lesion_in_region)
    tile_area = tiles[0].area
    fractions = shapely.area(selected_lesion) / tile_area
    covered = shapely.union_all(selected_lesion)
    positions = [record["box"][:2] for record in records]
    distances = [math.dist(a, b) / shared.PATCH_SIZE for a, b in combinations(positions, 2)]
    return {"hit": int((fractions > 0).any()),
            "hit_5pct": int((fractions >= MIN_FRACTION).any()),
            "effective_hr": int((fractions >= MIN_FRACTION).sum()),
            "purity": float(fractions.mean()), "retention": covered.area / lesion_in_region.area,
            "cluster_3x3": int(all(max(axis) - min(axis) <= 2 * shared.PATCH_SIZE
                                   for axis in zip(*positions))),
            "distance_grid_cells": mean(distances)}, covered


def sample_rows(context, args, fold):
    regions, _, _, _, info, lesions = fold_labels(context, args, fold)
    (old, eupe, current), plan_hashes = read_indexes(context, args, fold)
    key_map = json.loads(shared.HR_KEY_MAP_FILE.read_bytes())
    train_ids = set(info["train_slide_ids"])
    region_rows, wsi_rows = [], []
    by_slide = defaultdict(list)
    for region in regions:
        if region.slide_id not in lesions:
            continue
        lesion = lesions[region.slide_id]
        side = shared.HR_SIDE * region.hr_downsample
        sampled = lesion.intersection(shapely.box(region.x, region.y, region.x + side, region.y + side))
        if sampled.area <= 0:
            continue
        key = shared.cache_key(region.hr_path, key_map)
        plans = (old[key], eupe[key][:4], eupe[key], current[key][:4], current[key])
        row = {"fold": fold, "slide_id": region.slide_id, "region_key": key,
               "scope": "inner_train" if region.slide_id in train_ids else "inner_val",
               "lesion_area_px2": sampled.area}
        areas = {}
        for method, records in zip(METHODS, plans, strict=True):
            stats, areas[method] = region_metrics(sampled, records)
            row.update({f"{method}_{metric}": value for metric, value in stats.items()})
        region_rows.append(row)
        by_slide[region.slide_id].append((row, sampled, areas))

    for slide, values in by_slide.items():
        sampled = shapely.union_all([value[1] for value in values])
        full_area = lesions[slide].area
        row = {"fold": fold, "slide_id": slide, "scope": values[0][0]["scope"],
               "lesion_area_px2": sampled.area, "whole_wsi_lesion_area_px2": full_area,
               "lesion_regions": len(values)}
        for method in METHODS:
            area = shapely.union_all([item[2][method] for item in values]).area
            row.update({f"{method}_hit": int(area > 0),
                        f"{method}_hit_5pct": max(v[0][f"{method}_hit_5pct"] for v in values),
                        f"{method}_retention": area / sampled.area,
                        f"{method}_whole_wsi_retention": area / full_area})
        wsi_rows.append(row)
    return region_rows, wsi_rows, {**plan_hashes, "annotated_wsis": len(lesions),
                                  "without_sampled_lesion_wsis": len(lesions) - len(by_slide)}


def size_groups(rows):
    cuts = np.quantile([r["lesion_area_px2"] for r in rows if r["scope"] == "inner_train"], [1/3, 2/3])
    for row in rows:
        row["size_group"] = ("small", "medium", "large")[np.searchsorted(cuts, row["lesion_area_px2"])]
    return cuts.tolist()


def summarize(rows, fold, scope, level, size):
    summary = {"fold": fold, "scope": scope, "level": level, "size_group": size, "n": len(rows)}
    if not rows:
        return summary
    for key in rows[0]:
        if key.startswith(tuple(f"{method}_" for method in METHODS)):
            summary[key] = mean(r[key] for r in rows)
    for method in METHODS.keys() - {"resnet4"}:
        summary[f"{method}_added_hits"] = sum(r[f"{method}_hit"] > r["resnet4_hit"] for r in rows)
        summary[f"{method}_added_misses"] = sum(r[f"{method}_hit"] < r["resnet4_hit"] for r in rows)
    for family in ("eupe", "c"):
        missed = [r for r in rows if not r[f"{family}4_hit"]]
        rescued = sum(r[f"{family}6_hit"] for r in missed)
        summary.update({f"{family}_top4_missed": len(missed), f"{family}_top6_rescued": rescued,
                        f"{family}_top6_rescue_rate": rescued / len(missed) if missed else None})
    return summary


def write_csv(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def five_fold_average(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["level"], row["size_group"]].append(row)
    result = []
    for (scope, level, size), members in groups.items():
        fields = dict.fromkeys(key for r in members for key in r if key not in
                               {"scope", "level", "size_group", "fold"})
        values = {name: [r[name] for r in members if r.get(name) is not None] for name in fields}
        result.append({"scope": scope, "level": level, "size_group": size,
                       "folds_contributing": {k: len(v) for k, v in values.items()},
                       **{k: mean(v) if v else None for k, v in values.items()}})
    return result


def markdown(averages):
    result = ["# C 组五折病灶覆盖率比较", "",
              "以下指标为取块器内部 Val 的逐折算术平均。Region 和 WSI 命中率以有采样病灶者为分母。"
              "5% 命中指至少一块所选 HR 的病灶占比达到 5%。纯度为所选 HR 病灶占比的均值。", "",
              "病灶保留率的分母为 Region 内病灶面积或 WSI 内所有已采样区域病灶几何并集。"
              "另列完整 WSI XML 病灶面积作分母的结果。所选 HR 覆盖面积均用几何并集。"
              "小、中、大病灶按每折内部 Train 已采样病灶面积三分位分组。", "",
              "| 方案 | Region Hit | Region Hit ≥5% | WSI Hit | WSI Hit ≥5% | HR 纯度 | Region 保留 | WSI 采样区保留 | 完整 WSI 保留 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    region, wsi = (next(r for r in averages if (r["scope"], r["level"], r["size_group"])
                        == ("inner_val", level, "all")) for level in ("region", "wsi"))
    for method, name in METHODS.items():
        values = [region[f"{method}_hit"], region[f"{method}_hit_5pct"],
                  wsi[f"{method}_hit"], wsi[f"{method}_hit_5pct"], region[f"{method}_purity"],
                  region[f"{method}_retention"], wsi[f"{method}_retention"],
                  wsi[f"{method}_whole_wsi_retention"]]
        result.append("| " + " | ".join([name, *(f"{value:.2%}" for value in values)]) + " |")
    result.extend(["", "逐折表及五折汇总另列内部 Train、全部外层 Train、病灶大小分组、"
                   "新增命中与漏检、聚集度、距离及 Top6 补救率。C 组同时改变预训练与监督标签，"
                   "该对照无法估计任一变量的单独效应。", ""])
    return "\n".join(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=Path("/data/hr_cache"))
    args = parser.parse_args()
    protocol = load_protocol()
    samples, provenance = load_data(protocol, args)
    context = shared.manifest_regions(samples, provenance), samples, protocol, provenance
    details = {"region": [], "wsi": []}
    rows, source_info = [], []
    for fold in range(5):
        regions, wsis, inputs = sample_rows(context, args, fold)
        inputs["size_thresholds_level0_px2"] = {}
        for level, data in (("region", regions), ("wsi", wsis)):
            details[level].extend(data)
            inputs["size_thresholds_level0_px2"][level] = size_groups(data)
            for scope in ("outer_train", "inner_train", "inner_val"):
                for size in ("all", "small", "medium", "large"):
                    selected = [r for r in data if (scope == "outer_train" or r["scope"] == scope)
                                and (size == "all" or r["size_group"] == size)]
                    rows.append(summarize(selected, fold, scope, level, size))
        source_info.append(dict(inputs, fold=fold))
        print(f"[C diagnosis] fold {fold} complete: {len(regions)} lesion Regions, {len(wsis)} WSIs", flush=True)
    averages = five_fold_average(rows)
    output = args.run / "selector_diagnostics"
    output.mkdir()
    for level, data in details.items():
        write_csv(output / f"{level}_details.csv", data)
    write_csv(output / "fold_summary.csv", rows)
    shared.write_new_json(output / "five_fold_summary.json", {"fold_inputs": source_info, "averages": averages})
    (output / "diagnosis.md").write_text(markdown(averages), encoding="utf-8")


if __name__ == "__main__":
    main()
