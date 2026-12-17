"""Add an attention-weighted HR difference to each parent LR embedding."""

import torch
from torch import nn


class RegionEvidence(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.project = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, lr, hr):
        difference = hr - lr
        weights = torch.softmax(self.score(difference), dim=1)
        evidence = (weights * difference).sum(dim=1, keepdim=True)
        return lr + self.project(evidence)
