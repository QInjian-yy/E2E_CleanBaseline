from importlib.util import find_spec
import io
from pathlib import Path
import unittest
from zipfile import ZipFile

import torch
from torch import nn

from E2E_CleanBaseline.partial_tuning import train as hr
from E2E_CleanBaseline.partial_tuning.train_hr_rank import rank_forward


class TinyMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads = 8
        self.attn_plus_fn = nn.Identity()

    def forward(self, features):
        raw = self.attn_plus_fn(features[..., :1].unsqueeze(1).expand(-1, self.n_heads, -1, -1))
        return raw.mean(dim=(1, 2)).expand(-1, 2)


class RankForwardTests(unittest.TestCase):
    def test_cross_attention_updates_only_the_matching_lr_token(self):
        torch.manual_seed(3)
        model = nn.ModuleDict({"encoder": nn.Identity(), "mil": TinyMIL(),
                               "region_cross_attention": nn.MultiheadAttention(8, 2, batch_first=True)})
        config = {"encoder_chunk_size": None, "gradient_checkpointing": False}
        lr = torch.randn(2, 8)
        images = torch.randn(8, 8)
        changed = images.clone()
        changed[:4] += 2
        pairs = (torch.tensor([4]), torch.tensor([2]))
        inputs = []
        with model["mil"].register_forward_pre_hook(lambda _m, args: inputs.append(args[0].reshape(2, 5, 8))):
            _, rank = rank_forward(model, images, pairs, config, lr_images=lr)
            rank_forward(model, changed, pairs, config, lr_images=lr)
        before, after = inputs
        torch.testing.assert_close(before[:, 1:].reshape_as(images), images, rtol=0, atol=0)
        torch.testing.assert_close(after[:, 1:].reshape_as(changed), changed, rtol=0, atol=0)
        torch.testing.assert_close(before[1], after[1], rtol=0, atol=0)
        self.assertFalse(torch.allclose(before[0, 0], after[0, 0]))
        torch.testing.assert_close(rank, nn.functional.softplus(1 - (images[4, 0] - images[2, 0])))

    def test_lr_interleaving_preserves_hr_pair_indices(self):
        model = nn.ModuleDict({"encoder": nn.Identity(), "mil": TinyMIL()})
        config = {"encoder_chunk_size": None, "gradient_checkpointing": False}
        lr = torch.tensor([[100.0], [200.0]], requires_grad=True)
        images = torch.arange(8.0).reshape(8, 1).requires_grad_()
        pairs = (torch.tensor([4]), torch.tensor([2]))
        logits, rank = rank_forward(model, images, pairs, config, lr_images=lr)
        expected, _ = hr.forward_bag(model, lr, images, gradient_checkpointing=False)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(rank, torch.nn.functional.softplus(torch.tensor(-1.0)))
        rank.backward()
        torch.testing.assert_close(lr.grad, torch.zeros_like(lr))
        self.assertLess(float(images.grad[4]), 0)
        self.assertGreater(float(images.grad[2]), 0)

    def test_original_logits_and_rank_gradient(self):
        model = nn.ModuleDict({"encoder": nn.Identity(), "mil": TinyMIL()})
        config = {"encoder_chunk_size": None, "gradient_checkpointing": False}
        images = torch.tensor([[0.0], [2.0], [8.0]], requires_grad=True)
        expected, _ = hr.forward_bag(model, None, images, gradient_checkpointing=False)
        self.assertEqual(rank_forward(model, images, None, config)[1], None)

        logits, rank = rank_forward(model, images, (torch.tensor([0]), torch.tensor([1])), config)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(rank, torch.nn.functional.softplus(torch.tensor(3.0)))
        rank.backward()
        self.assertLess(float(images.grad[0]), 0)
        self.assertGreater(float(images.grad[1]), 0)
        self.assertEqual(float(images.grad[2]), 0)
        self.assertEqual(len(model["mil"].attn_plus_fn._forward_hooks), 0)


def contour(group, x, width):
    vertices = [(x, 1024), (x + width, 1024), (x + width, 1536), (x, 1536)]
    points = "".join(f'<Coordinate Order="{i}" X="{a}" Y="{b}"/>' for i, (a, b) in enumerate(vertices))
    return f'<Annotation Type="Polygon" PartOfGroup="{group}"><Coordinates>{points}</Coordinates></Annotation>'


@unittest.skipUnless(find_spec("shapely"), "HR rank geometry requires Shapely")
class RankLabelTests(unittest.TestCase):
    def test_labels_in_cache_order_and_ce_only_fallback(self):
        import hashlib
        from E2E_CleanBaseline.partial_tuning.hr_rank_labels import train_targets

        train = {"slide_id": "train", "label": 1, "hr_paths": [Path("/root/hr/images_8192/train_256_1024.jpg")]}
        path = train["hr_paths"][0]
        key = hashlib.sha256("/".join(path.parts[-3:]).encode()).hexdigest()
        # First crop is partial tumor, second free of annotation, third tumor, fourth excluded.
        index = {"regions": {"crop_set": [
            {"box": [0, col, 256, 256], "box_level0": [1024, 256 + 2 * col, 512, 512]}
            for col in (512, 768, 256, 0)
        ]}}
        pieces = contour("_0", 768, 256) + contour("_0", 1280, 10) + contour("_2", 300, 100)
        xml = f"<ASAP_Annotations><Annotations>{pieces}</Annotations></ASAP_Annotations>"
        archive = io.BytesIO()
        with ZipFile(archive, "w") as annotations:
            annotations.writestr("train.xml", xml)
            annotations.writestr("val.xml", xml)
            annotations.writestr("bad.xml", "invalid XML")
        with ZipFile(archive) as annotations:
            targets, audit = train_targets([
                train, {"slide_id": "missing", "label": 1}, {"slide_id": "bad", "label": 1},
                {"slide_id": "normal", "label": 0},
            ], index, {key: "crop_set"}, annotations)
        self.assertEqual(set(targets), {"train"})
        self.assertEqual([ids.tolist() for ids in targets["train"]], [[2], [1]])
        self.assertEqual(audit["pairs"], 1)
        self.assertEqual(audit["missing_xml"], 1)
        self.assertEqual(audit["unreliable_xml"], 1)
        self.assertNotIn("val", audit["train_xml_sha256"])


if __name__ == "__main__":
    unittest.main()
