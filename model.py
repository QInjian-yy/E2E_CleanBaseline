"""Connect the native EUPE readout to the upstream ABMILX classifier."""

import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .prepare_official import ABMILX_DIR, EUPE_DIR, WEIGHT_FILE, verify_weights

MIL_KWARGS = dict(inner_dim=256, n_heads=8, mil_norm="ln", mil_bias=False,
                  act="gelu", dropout=0.25, attn_type="mlp", attn_plus=True,
                  sdpa_type="torch")


def build_model(device, encoder_trainable, *, pretrained=True):
    if not (EUPE_DIR / "hubconf.py").is_file() or not (ABMILX_DIR / "modules/abmilx.py").is_file():
        raise FileNotFoundError("Run python -m E2E_CleanBaseline.prepare_official first")
    # ABMILX's upstream absolute `modules` import needs this source directory.
    if str(ABMILX_DIR) not in sys.path:
        sys.path.insert(0, str(ABMILX_DIR))
    from modules.abmilx import DAttentionX

    encoder = torch.hub.load(str(EUPE_DIR), "eupe_convnext_tiny", source="local", pretrained=False)
    if pretrained:
        verify_weights()
        weights = torch.load(WEIGHT_FILE, map_location="cpu", weights_only=True)
        missing, extras = encoder.load_state_dict(weights, strict=False)
        if missing or len(extras) != 8 or any(not key.startswith("projectors.heads.") for key in extras):
            raise RuntimeError(f"Unexpected EUPE checkpoint keys: missing={missing}, unused={extras}")
        print(f"EUPE pretrained: all backbone keys loaded, {len(extras)} distillation projector keys unused")

    if encoder_trainable == "last_stage":
        encoder.requires_grad_(False)
        encoder.downsample_layers[-1].requires_grad_(True)
        encoder.stages[-1].requires_grad_(True)
        encoder.norm.requires_grad_(True)
    elif encoder_trainable != "all":
        raise ValueError("encoder_trainable must be all or last_stage")

    mil = DAttentionX(input_dim=encoder.embed_dim, n_classes=2, **MIL_KWARGS)
    return nn.ModuleDict({"encoder": encoder, "mil": mil}).to(device)


def encode_regions(encoder, images, chunk_size=None, *, gradient_checkpointing=True):
    chunks = (images,) if chunk_size is None else images.split(chunk_size)
    if gradient_checkpointing and encoder.training and torch.is_grad_enabled():
        # Recomputation keeps all regions in the same graph and limits activation memory.
        features = [checkpoint(encoder, chunk, use_reentrant=False) for chunk in chunks]
    else:
        features = [encoder(chunk) for chunk in chunks]
    return features[0] if len(features) == 1 else torch.cat(features, dim=0)


def forward_bag(model, images, chunk_size=None, *, gradient_checkpointing=True):
    features = encode_regions(model["encoder"], images, chunk_size,
                              gradient_checkpointing=gradient_checkpointing)
    return model["mil"](features.unsqueeze(0))


def parameter_counts(model):
    return {
        name: {
            "total": sum(p.numel() for p in module.parameters()),
            "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
        }
        for name, module in (("encoder", model["encoder"]), ("mil", model["mil"]), ("model", model))
    }
