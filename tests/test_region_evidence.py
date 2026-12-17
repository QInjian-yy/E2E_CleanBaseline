import unittest

import torch
from torch import nn
import yaml

from E2E_CleanBaseline.partial_tuning import train
from E2E_CleanBaseline.partial_tuning.region_evidence import RegionEvidence


class CaptureMIL(nn.Module):
    def forward(self, tokens):
        self.tokens = tokens
        return tokens.mean(dim=1).sum(dim=-1, keepdim=True)


class RegionEvidenceTests(unittest.TestCase):
    def test_recipe_matches_g6(self):
        baseline = yaml.safe_load((train.PACKAGE_DIR / "config_lrhr_5e6.yaml").read_text())
        candidate = yaml.safe_load((train.PACKAGE_DIR / "config_g20.yaml").read_text())
        self.assertEqual(candidate, {"region_evidence": True, **baseline})
        for bad in ({"input_mode": "hr"}, {"region_film": True},
                    {"region_cross_attention": True}, {"region_evidence": 1}):
            with self.assertRaises(ValueError):
                train.load_config({**candidate, **bad}, fast=True)

    def test_identity_locality_and_optimizer_update(self):
        torch.manual_seed(4)
        module = RegionEvidence(8)
        mil = CaptureMIL()
        model = nn.ModuleDict({"encoder": nn.Identity(), "mil": mil, "region_evidence": module})
        lr, hr = torch.randn(2, 8), torch.randn(8, 8)
        logits, shape = train.forward_bag(model, lr, hr, gradient_checkpointing=False)
        self.assertEqual(shape, (10, 8))
        torch.testing.assert_close(mil.tokens[0, ::5], lr, rtol=0, atol=0)
        torch.testing.assert_close(mil.tokens[0].reshape(2, 5, 8)[:, 1:], hr.reshape(2, 4, 8))

        config = train.load_config({"encoder_lr": 5e-6, "mil_lr": 2e-4, "weight_decay": 0.01}, fast=True)
        optimizer = train.make_optimizer(model, config)
        logits.sum().backward()
        self.assertIsNotNone(module.project.weight.grad)
        optimizer.step()
        train.forward_bag(model, lr, hr, gradient_checkpointing=False)
        changed = mil.tokens[0].reshape(2, 5, 8)[:, 0].clone()
        self.assertFalse(torch.equal(changed, lr))
        altered = hr.clone()
        altered[:4] += 3
        train.forward_bag(model, lr, altered, gradient_checkpointing=False)
        local = mil.tokens[0].reshape(2, 5, 8)[:, 0]
        self.assertFalse(torch.equal(local[0], changed[0]))
        torch.testing.assert_close(local[1], changed[1], rtol=0, atol=0)
