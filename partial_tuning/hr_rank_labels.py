"""Label the existing HR crops with CAMELYON16 training XML polygons."""

from collections import Counter
import hashlib
import json
from xml.etree import ElementTree as ET

import numpy as np
import shapely

from .train import PATCH_SIZE, cache_key

MIN_TUMOR_FRACTION = 0.05
TUMOR_GROUPS = {"_0", "_1", "tumor", "metastases"}
EXCLUSION_GROUPS = {"_2", "exclusion"}


def tumor_geometry(xml):
    positive, exclusions = [], []
    for annotation in ET.fromstring(xml).findall("./Annotations/Annotation"):
        group = annotation.get("PartOfGroup", "").strip().lower()
        kind = annotation.get("Type", "").strip().lower()
        vertices = sorted(annotation.findall("./Coordinates/Coordinate"),
                          key=lambda point: int(point.attrib["Order"]))
        coords = [(float(point.attrib["X"]), float(point.attrib["Y"])) for point in vertices]
        if kind not in ("polygon", "spline") or group not in TUMOR_GROUPS | EXCLUSION_GROUPS:
            raise ValueError("Unsupported CAMELYON16 annotation")
        if len(coords) < 3 or not np.isfinite(coords).all():
            raise ValueError("Incomplete CAMELYON16 contour")
        polygon = shapely.make_valid(shapely.Polygon(coords))
        if polygon.area <= 0:
            raise ValueError("CAMELYON16 contour has no area")
        (positive if group in TUMOR_GROUPS else exclusions).append(polygon)
    excluded = shapely.union_all(exclusions)
    tumor = shapely.union_all(positive).difference(excluded)
    if tumor.area <= 0:
        raise ValueError("XML contains no usable tumor annotation")
    return tumor, excluded


def crop_labels(sample, cache_index, key_map, tumor, excluded):
    # The order matches load_hr: manifest region order, then stored selector rank.
    boxes = []
    for path in sample["hr_paths"]:
        slide, region_x, region_y = path.stem.rsplit("_", 2)
        for record in cache_index["regions"][cache_key(path, key_map)]:
            top, left, height, width = record["box"]
            y, x, height0, width0 = record["box_level0"]
            if (slide != sample["slide_id"] or (height, width) != (PATCH_SIZE, PATCH_SIZE)
                    or (height0, width0) != (2 * height, 2 * width)
                    or (y, x) != (int(region_y) + 2 * top, int(region_x) + 2 * left)):
                raise ValueError(f"HR crop coordinates disagree with the native export for {sample['slide_id']}")
            boxes.append((x, y, x + width0, y + height0))
    tiles = shapely.box(*np.asarray(boxes).T)
    overlap = shapely.area(shapely.intersection(tumor, tiles))
    exclusion_overlap = shapely.area(shapely.intersection(excluded, tiles))
    positive = overlap >= MIN_TUMOR_FRACTION * shapely.area(tiles)
    negative = (overlap == 0) & (exclusion_overlap == 0)
    return np.flatnonzero(positive), np.flatnonzero(negative)


def train_targets(train_samples, cache_index, key_map, annotations):
    """Yield index pairs only for positive Train bags with usable XML and HRs."""
    targets, xml_hashes = {}, {}
    counts = Counter(train_positive=0, missing_xml=0, unreliable_xml=0,
                     no_pair=0, rank_wsis=0, positive_crops=0, negative_crops=0, pairs=0)
    for sample in train_samples:
        if sample["label"] != 1:
            continue
        counts["train_positive"] += 1
        slide = sample["slide_id"]
        try:
            xml = annotations.read(f"{slide}.xml")
        except KeyError:
            counts["missing_xml"] += 1
            continue
        xml_hashes[slide] = hashlib.sha256(xml).hexdigest()
        try:
            tumor, excluded = tumor_geometry(xml)
        except (ET.ParseError, ValueError, KeyError, shapely.errors.GEOSException):
            counts["unreliable_xml"] += 1
            continue
        positive, negative = crop_labels(sample, cache_index, key_map, tumor, excluded)
        if not positive.size or not negative.size:
            counts["no_pair"] += 1
            continue
        targets[slide] = positive, negative
        counts.update(rank_wsis=1, positive_crops=positive.size,
                      negative_crops=negative.size, pairs=positive.size * negative.size)
    digest_payload = {slide: [pos.tolist(), neg.tolist()] for slide, (pos, neg) in targets.items()}
    counts = {name: int(value) for name, value in counts.items()}
    report = {**counts, "train_xml_sha256": xml_hashes,
              "targets_sha256": hashlib.sha256(json.dumps(digest_payload, sort_keys=True).encode()).hexdigest()}
    return targets, report
