from copy import deepcopy
import unittest
from unittest.mock import patch

import torch
from torch import nn

from E2E_CleanBaseline import model
from E2E_CleanBaseline.partial_tuning.train import forward_bag


class SpyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(3, 16).requires_grad_(False)
        self.trainable = nn.Sequential(nn.Linear(16, 8), nn.GELU(), nn.Dropout(0.2))
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return self.trainable(self.frozen(x.flatten(1)))


class SpyMIL(nn.Linear):
    def forward(self, x):
        return super().forward(x.mean(dim=1))


class GradientCheckpointingTests(unittest.TestCase):
    def test_on_off_outputs_loss_gradients_and_updates(self):
        torch.manual_seed(12)
        initial = nn.ModuleDict({"encoder": SpyEncoder(), "mil": SpyMIL(8, 2)})
        images, crops = torch.randn(3, 3, 1, 1), torch.randn(12, 3, 1, 1)
        results = []
        for enabled in (True, False):
            modules = deepcopy(initial)
            optimizer = torch.optim.AdamW((p for p in modules.parameters() if p.requires_grad))
            features = []
            hook = modules["encoder"].register_forward_hook(lambda module, inputs, f: features.append(f.detach()))
            torch.manual_seed(100)
            with patch.object(model, "checkpoint", wraps=model.checkpoint) as wrapper:
                logits, shape = forward_bag(modules, images, crops, gradient_checkpointing=enabled)
                self.assertEqual(shape, (15, 8))
                self.assertEqual(modules["encoder"].calls, [3, 12])
                self.assertEqual(wrapper.call_count, 2 if enabled else 0)
                loss = nn.functional.cross_entropy(logits, torch.tensor([1]))
                loss.backward()
            hook.remove()
            self.assertEqual(len(modules["encoder"].calls), 4 if enabled else 2)
            gradients = {}
            for name, param in modules.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    gradients[name] = param.grad.clone()
                else:
                    self.assertIsNone(param.grad)
            optimizer.step()
            for name, param in modules.named_parameters():
                if not param.requires_grad:
                    torch.testing.assert_close(param, initial.get_parameter(name), atol=0, rtol=0)
            results.append((features[:2], logits.detach(), loss.detach(), gradients, modules.state_dict()))
        torch.testing.assert_close(results[0], results[1], atol=1e-7, rtol=1e-6)

    def test_chunking_still_passes_one_full_bag(self):
        modules = nn.ModuleDict({"encoder": SpyEncoder(), "mil": SpyMIL(8, 2)})
        lr = torch.randn(5, 3, 1, 1)
        hr = torch.randn(20, 3, 1, 1)
        logits, shape = forward_bag(modules, lr, hr, chunk_size=4, gradient_checkpointing=False)
        self.assertEqual(modules["encoder"].calls, [4, 1] + [4] * 5)
        self.assertEqual(shape, (25, 8))
        self.assertEqual(logits.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
