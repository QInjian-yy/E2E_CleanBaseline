"""Read the existing Seed123 Native512 whole-slide bags."""

from torchvision.transforms.functional import normalize

from camil_data import read_camil_protocol
from wsi_data import load_images

from .prepare_official import HERE

REGION_SIZE = 512
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
PROTOCOL_SHA256 = "37c2e2482f2fa507aa4b0f0270582f21af29f4d8d010635e16b4b8040debc70b"


def load_protocol():
    protocol = read_camil_protocol(HERE / "protocol")
    if protocol.provenance["protocol"]["sha256"] != PROTOCOL_SHA256:
        raise ValueError("Expected the archived CAMELYON16 Seed123 source-stratified protocol")
    return protocol


def load_lr(sample, device):
    images = load_images(sample["lr_paths"], REGION_SIZE)
    return normalize(images, RGB_MEAN, RGB_STD, inplace=True).to(device)
