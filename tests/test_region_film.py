import unittest

import torch
from torch import nn
import yaml

from E2E_CleanBaseline.partial_tuning import train as hr
from E2E_CleanBaseline.partial_tuning.region_film import RegionFiLM
from E2E_CleanBaseline.partial_tuning.train_hr_rank import rank_forward


class ToyMIL(nn.Module):
    n_heads = 1

    def __init__(self):
        super().__init__()
        self.attn_plus_fn = nn.Identity()

    def forward(self, tokens):
        self.tokens = tokens.reshape(-1, 5, tokens.shape[-1])
        return self.attn_plus_fn(tokens[..., :1].unsqueeze(1)).mean(dim=(1, 2))


class RegionFiLMTests(unittest.TestCase):
    def test_recipe(self):
        def config(name):
            return hr.load_config(yaml.safe_load((hr.PACKAGE_DIR / name).read_text()), fast=True)

        reference = config("config_lrhr_5e6_seed2.yaml")
        self.assertEqual(config("config_g18.yaml"), dict(reference, region_film=True))
        for overrides in ({"input_mode": "hr"}, {"region_cross_attention": True}, {"region_film": 1}):
            with self.assertRaises(ValueError):
                hr.load_config({**reference, "region_film": True, **overrides})

    def test_identity_update_locality_and_rank_indices(self):
        torch.manual_seed(42)
        mil = ToyMIL()
        film = RegionFiLM(8)
        model = nn.ModuleDict({"encoder": nn.Identity(), "mil": mil, "region_film": film})
        config = hr.load_config({"weight_decay": 0.01, "mil_lr": 2e-4, "encoder_lr": 5e-6}, fast=True)
        optimizer = hr.make_optimizer(model, config)
        lr, images = torch.randn(2, 8), torch.randn(8, 8)
        pairs = torch.tensor([4]), torch.tensor([2])

        def run(parent):
            _, loss = rank_forward(model, images, pairs, config, lr_images=parent)
            children = mil.tokens[:, 1:].reshape_as(images)
            torch.testing.assert_close(mil.tokens[:, 0], parent, atol=0, rtol=0)
            torch.testing.assert_close(loss, nn.functional.softplus(1 - (children[4, 0] - children[2, 0])))
            return children, loss

        original, loss = run(lr)
        torch.testing.assert_close(original, images, atol=0, rtol=0)
        loss.backward()
        optimizer.step()
        updated, _ = run(lr)
        self.assertFalse(torch.equal(updated, original))
        alternate = lr.clone()
        alternate[0] *= -1
        changed, _ = run(alternate)
        torch.testing.assert_close(updated[4:], changed[4:], atol=0, rtol=0)
        self.assertTrue((updated[:4] != changed[:4]).any(dim=1).all())
        restored = RegionFiLM(8)
        restored.load_state_dict(film.state_dict(), strict=True)
        torch.testing.assert_close(restored(lr[:, None], images.view(2, 4, 8)).reshape_as(images), updated)
