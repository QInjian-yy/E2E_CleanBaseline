"""Cut five-fold EUPE HR plans on a Linux CPU host with Pillow installed."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def crop_tiles(source, boxes, patches):
    with Image.open(source) as image:
        if image.size != (8192, 8192):
            raise ValueError(f"Expected a native 8192x8192 HR image: {source}")
        for (top, left, height, width), filename in boxes.items():
            image.crop((left, top, left + width, top + height)).convert("RGB").save(patches / filename)


def load_plans(plans_dir, roots):
    plans = [json.loads((plans_dir / f"fold_{fold}.json").read_text(encoding="utf-8"))
             for fold in range(5)]
    paths, sources = plans[0]["hr_paths"], plans[0]["sources"]
    for source, root in roots.items():
        manifest = sources[source]
        path = root / manifest["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError(f"Source manifest differs from the one used for LR scoring: {path}")

    for fold, plan in enumerate(plans):
        index = plan["index"]
        if (plan["hr_paths"] != paths or plan["sources"] != sources
                or index["selector_fold"] != fold or index["k"] != 6
                or index["scale"] != 16 or index["patch_size"] != 256
                or index["num_regions"] != len(paths) or index["regions"].keys() != paths.keys()):
            raise ValueError(f"Incompatible coordinate plan for fold {fold}")
    return plans, paths


def prepare_source_paths(paths, roots):
    originals = {}
    for key, (source, relative_path) in paths.items():
        path = Path(relative_path)
        if (len(path.parts) != 2 or path.parts[0] != "images_8192"
                or path.suffix.lower() != ".jpg"):
            raise ValueError(f"Unexpected HR path from plan: {path}")
        original = roots[source] / path
        if not original.is_file():
            raise FileNotFoundError(original)
        originals[key] = original
    return originals


def render(plans, originals, output):
    output.mkdir(parents=True, exist_ok=False)
    patches = output / "patches"
    patches.mkdir()
    indexes = [plan["index"] for plan in plans]

    total = 0
    for count, (key, source) in enumerate(originals.items(), start=1):
        boxes = {}
        for index in indexes:
            records = index["regions"][key]
            positions = set()
            for record in records:
                top, left, height, width = box = tuple(record["box"])
                if (height != 256 or width != 256 or top % 256 or left % 256
                        or not 0 <= top <= 7936 or not 0 <= left <= 7936):
                    raise ValueError(f"Invalid crop box {box} for {source}")
                positions.add(box)
                record["filename"] = f"{key}_{top // 256}_{left // 256}.png"
                boxes[box] = record["filename"]
            if len(records) != 6 or len(positions) != 6:
                raise ValueError(f"Expected six distinct crop positions for {source}")
        crop_tiles(source, boxes, patches)
        total += len(boxes)
        if count % 100 == 0 or count == len(originals):
            print(f"Regions {count}/{len(originals)}, unique PNGs {total}", flush=True)

    for index in indexes:
        for k in (4, 6):
            fold = index["selector_fold"]
            cache_dir = output / f"fold_{fold}_top{k}"
            cache_dir.mkdir()
            (cache_dir / "patches").symlink_to("../patches", target_is_directory=True)
            view = dict(index, k=k, regions={key: records[:k] for key, records in index["regions"].items()})
            temporary = cache_dir / "index.json.part"
            temporary.write_text(json.dumps(view, separators=(",", ":")), encoding="utf-8")
            temporary.replace(cache_dir / "index.json")
    print(f"Complete: {total} PNGs and five indexes each for Top4 and Top6 in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans-dir", type=Path, required=True, help="Directory with fold_0.json through fold_4.json")
    parser.add_argument("--train-root", type=Path, required=True, help="Original Native512 Train export")
    parser.add_argument("--test-root", type=Path, required=True, help="Original Native512 Test export")
    parser.add_argument("--output", type=Path, required=True, help="New directory for PNGs and cache indexes")
    args = parser.parse_args()
    roots = {"official_train": args.train_root, "official_test": args.test_root}
    plans, paths = load_plans(args.plans_dir, roots)
    render(plans, prepare_source_paths(paths, roots), args.output)


if __name__ == "__main__":
    main()
