"""Use the parent LR embedding to modulate each of its HR embeddings."""

from torch import nn


class RegionFiLM(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())
        self.affine = nn.Linear(hidden, 2 * dim)
        # Preserve the original HR tokens at initialization.
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, lr, hr):
        # [regions, 1, dim] broadcasts only across the four children.
        delta, shift = self.affine(self.context(lr)).chunk(2, dim=-1)
        return hr + (hr * delta + shift)
