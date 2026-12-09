"""Check the official checkpoints and whole-bag gradients with synthetic LR pixels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
import yaml
from PIL import Image

from .data_support.augmentation import AugmentedPath, TransformParams
from .dataset import REGION_SIZE, RGB_MEAN, RGB_STD, load_lr, load_protocol
from .model import build_model, forward_bag, parameter_counts
from .train import CONFIG, make_optimizer


def check_lr_reader():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "lr.png"
        image = Image.new("RGB", (REGION_SIZE, REGION_SIZE), color=(0, 0, 0))
        image.paste((255, 128, 0), (REGION_SIZE // 2, 0, REGION_SIZE, REGION_SIZE))
        image.save(path)
        sample = {"lr_paths": [AugmentedPath(path, TransformParams(True, False, 0))]}
        images = load_lr(sample, torch.device("cpu"))
        expected = (torch.tensor([1, 128 / 255, 0]) - torch.tensor(RGB_MEAN)) / torch.tensor(RGB_STD)
        assert images.shape == (1, 3, REGION_SIZE, REGION_SIZE)
        torch.testing.assert_close(images[0, :, 0, 0], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(1)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    chunk_size = config["encoder_chunk_size"]
    amp = config["precision"] == "bf16" and device.type == "cuda"

    protocol = load_protocol()
    max_regions = max(slide["n_regions"] for slide in protocol.slides.values())
    assert len(protocol.slides) == 393 and len(protocol.folds) == 5
    assert sum(slide["n_regions"] for slide in protocol.slides.values()) == 6531
    check_lr_reader()
    print(f"Seed123: 393 slides, 6531 LR regions, five folds, largest bag N={max_regions}")

    model = build_model(device, config["encoder_trainable"])
    types = {type(module).__module__ for module in model.modules()}
    assert all(name.startswith(("eupe.", "modules.abmilx", "torch.nn.")) for name in types), types
    counts = parameter_counts(model)
    print(f"parameters={counts}; modules={sorted(types)}")
    shape = []
    hook = model["mil"].register_forward_pre_hook(lambda module, inputs: shape.append(tuple(inputs[0].shape)))
    model.eval()
    for n in (1, chunk_size + 1):
        images = torch.randn(n, 3, REGION_SIZE, REGION_SIZE, device=device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = forward_bag(model, images, chunk_size)
        assert shape[-1] == (1, n, model["encoder"].embed_dim) and logits.shape == (1, 2)
        assert logits.isfinite().all()
        print(f"eval {tuple(images.shape)} -> {shape[-1][1:]} -> {shape[-1]} -> {tuple(logits.shape)}")

    n = max_regions if device.type == "cuda" else chunk_size + 1
    images = torch.randn(n, 3, REGION_SIZE, REGION_SIZE, device=device)
    target = torch.tensor([1], dtype=torch.long, device=device)
    optimizer = make_optimizer(model, config)
    model.train()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        logits = forward_bag(model, images, chunk_size)
    loss = nn.CrossEntropyLoss()(logits.float(), target)
    assert shape[-1] == (1, n, model["encoder"].embed_dim) and logits.shape == (1, 2)
    assert loss.isfinite() and loss.ndim == 0 and loss.dtype == torch.float32
    loss.backward()
    trainable = [p for p in model["encoder"].parameters() if p.requires_grad]
    assert all(p.grad is not None for p in trainable)
    gradient = trainable[0].grad.norm()
    assert gradient.isfinite() and gradient > 0
    assert model["mil"].classifier.weight.grad.norm() > 0
    before = trainable[0].detach().clone()
    optimizer.step()
    assert not torch.equal(before, trainable[0])
    hook.remove()
    print(f"train {tuple(images.shape)} -> {shape[-1][1:]} -> {shape[-1]} -> {tuple(logits.shape)} -> CE {loss.item():.6f}")
    print(f"encoder grad norm={gradient.item():.6f}; gradients present for {len(trainable)} trainable encoder tensors")
    if device.type == "cuda":
        print(f"CUDA peak allocated={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
    print(f"PASS {device} {'bf16' if amp else 'fp32'}")


if __name__ == "__main__":
    main()
