"""Read the existing Seed123 Native512 whole-slide bags."""

import argparse
from pathlib import Path, PurePosixPath

from torchvision.transforms.functional import normalize

from .data_support.camil_data import load_camil_samples, read_camil_protocol
from .data_support.wsi_data import load_images
from .prepare_official import HERE

DEFAULT_DATA_ROOT = Path("/data/CAMELYON16")
REGION_SIZE = 512
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
PROTOCOL_SHA256 = "37c2e2482f2fa507aa4b0f0270582f21af29f4d8d010635e16b4b8040debc70b"


def load_protocol():
    protocol = read_camil_protocol(HERE / "protocol")
    if protocol.provenance["protocol"]["sha256"] != PROTOCOL_SHA256:
        raise ValueError("Expected the archived CAMELYON16 Seed123 source-stratified protocol")
    return protocol


def load_lr(sample, device, *, cache=None, executor=None):
    images = load_images(sample["lr_paths"], REGION_SIZE, cache=cache, executor=executor)
    return normalize(images, RGB_MEAN, RGB_STD, inplace=True).to(device)


def add_data_arguments(parser):
    parser.add_argument("--data-root", type=Path, help="parent of both Native512 exports (default for fit: /data/CAMELYON16)")
    parser.add_argument("--train-root", type=Path, help="override the original training Native512 export directory")
    parser.add_argument("--test-root", type=Path, help="override the original testing Native512 export directory")


def load_data(protocol, args, *, recorded=None):
    base = args.data_root or DEFAULT_DATA_ROOT
    roots = {"official_train": args.train_root, "official_test": args.test_root}
    for name, source in protocol.sources.items():
        if roots[name] is not None:
            continue
        if recorded is not None and args.data_root is None:
            roots[name] = recorded[f"{name}_manifest"]["data_root"]
        else:
            # The archived source provides the export name, not a server path.
            roots[name] = base / PurePosixPath(source["root"]).name
    samples, provenance = load_camil_samples(
        protocol, train_root=roots["official_train"], test_root=roots["official_test"], require_hr=False,
    )
    if recorded is not None:
        expected = {name: entry["sha256"] for name, entry in recorded.items()}
        actual = {name: entry["sha256"] for name, entry in provenance.items()}
        if actual != expected:
            raise ValueError("Test must use the original fitted data and protocol hashes")
    return samples, provenance


def main():
    parser = argparse.ArgumentParser(description="Verify the real Seed123 Native512 LR exports without training")
    add_data_arguments(parser)
    args = parser.parse_args()
    samples, provenance = load_data(load_protocol(), args)
    for source in ("official_train", "official_test"):
        print(f"{source}: {provenance[f'{source}_manifest']['data_root']}")
    print(f"Seed123: {len(samples)} WSI, {sum(s['n_regions'] for s in samples.values())} LR regions")


if __name__ == "__main__":
    main()
