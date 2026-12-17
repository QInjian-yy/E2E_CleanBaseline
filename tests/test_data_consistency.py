from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import normalize, to_tensor

from E2E_CleanBaseline.data_support.augmentation import AugmentedPath, TransformParams, apply_transform
from E2E_CleanBaseline.data_support.ram_cache import FastRAMCache
from E2E_CleanBaseline.data_support.wsi_data import Camelyon16WSI, load_images
from E2E_CleanBaseline.dataset import RGB_MEAN, RGB_STD, load_lr
from E2E_CleanBaseline.partial_tuning.train import forward_bag, load_hr, load_inputs


class DataConsistencyTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "patches").mkdir()
        rng = np.random.default_rng(567)
        self.sample = {"slide_id": "s", "n_regions": 2, "lr_paths": [], "hr_paths": []}
        self.index = {"selector_fold": 0, "regions": {}}
        self.key_map = {}
        for region in range(2):
            lr = self.root / f"lr{region}.png"
            hr = self.root / f"hr{region}.png"
            Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(lr)
            self.sample["lr_paths"].append(lr)
            self.sample["hr_paths"].append(hr)
            key = hashlib.sha256("/".join(hr.parts[-3:]).encode()).hexdigest()
            self.key_map[key] = str(region)
            names = [f"patch{region}_{crop}.png" for crop in (2, 0, 3, 1)]
            self.index["regions"][str(region)] = [{"filename": name} for name in names]
            for crop, name in enumerate(names):
                shape = (256, 256) if crop == 0 else (256, 256, 3)
                Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(self.root / "patches" / name)
        self.device = torch.device("cpu")

    def images(self, sample, cache, executor=None):
        return (load_lr(sample, self.device, cache=cache, executor=executor),
                load_hr(sample, self.root, self.index, self.key_map, self.device,
                        cache=cache, index_sha256="validated-index", executor=executor))

    def check_equal(self, a, b):
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_lr_hr_augmentation_normalization_and_random_order(self):
        dataset = Camelyon16WSI([self.sample],
                               {"enabled": True, "brightness": 0.15, "contrast": 0.15, "hue": 0.01})
        cache = FastRAMCache(8 * 2**20)
        rng_state = random.getstate()
        self.addCleanup(random.setstate, rng_state)
        random.seed(5)
        first = dataset[0]
        self.assertIs(first["lr_paths"][0].params, first["hr_paths"][0].params)
        before = random.getstate()
        reference = self.images(first, None)
        self.check_equal(reference, self.images(first, cache))
        self.check_equal(reference, self.images(first, cache))
        self.assertEqual(before, random.getstate())
        self.assertEqual(reference[0].shape, (2, 3, 512, 512))
        self.assertEqual(reference[1].shape, (8, 3, 256, 256))
        # Compute the first and second region's patches in the exact historical order.
        originals = []
        for i in range(2):
            for record in self.index["regions"][str(i)]:
                with Image.open(self.root / "patches" / record["filename"]) as source:
                    originals.append(to_tensor(apply_transform(source.convert("RGB"), first["lr_paths"][i].params)))
        self.check_equal([reference[1]], [normalize(torch.stack(originals), RGB_MEAN, RGB_STD)])
        self.assertEqual((cache.stats()["cache_hits"], cache.stats()["cache_misses"]), (10, 10))
        self.assertEqual(cache.stats()["cache_entries"], 10)
        self.assertEqual(cache.stats()["cache_bytes"], 2 * 512**2 * 3 + 8 * 256**2 * 3)
        second = dataset[0]
        self.assertNotEqual(first["lr_paths"][0].params, second["lr_paths"][0].params)
        self.check_equal(self.images(second, None), self.images(second, cache))
        val = dataset.evaluation_view()[0]
        self.check_equal(self.images(val, None), self.images(val, cache))
        with Image.open(val["lr_paths"][0]) as image:
            self.check_equal([self.images(val, cache)[0][0]], [normalize(to_tensor(image), RGB_MEAN, RGB_STD)])

    def test_threaded_pairing_order_rng_and_cache(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(17)
        data = Camelyon16WSI([self.sample], {"enabled": True, "brightness": 0.15, "contrast": 0.15,
                                             "saturation": 0.1, "hue": 0.01})
        sample = data[0]
        expected = self.images(sample, None)
        state = random.getstate()
        torch_state = torch.get_rng_state()
        cache = FastRAMCache(8 * 2**20)
        second_ready = threading.Event()

        def out_of_order(image, params):
            if image.width == 512 and params is sample["lr_paths"][0].params:
                self.assertTrue(second_ready.wait(timeout=5))
            result = apply_transform(image, params)
            if image.width == 512 and params is sample["lr_paths"][1].params:
                second_ready.set()
            return result

        with ThreadPoolExecutor(2) as pool:
            with patch("E2E_CleanBaseline.data_support.wsi_data.apply_transform", side_effect=out_of_order):
                self.check_equal(expected, self.images(sample, cache, pool))
            self.assertTrue(second_ready.is_set())
            self.check_equal(expected, self.images(sample, cache, pool))
            self.assertEqual((cache.stats()["cache_misses"], cache.stats()["cache_hits"]), (10, 10))
            self.assertEqual(state, random.getstate())
            self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
            next_sample = data[0]
            self.check_equal(self.images(next_sample, None), self.images(next_sample, cache, pool))
            plain = data.evaluation_view()[0]
            with patch.object(pool, "submit", side_effect=AssertionError("unexpected evaluation augmentation")):
                self.check_equal(self.images(plain, None), self.images(plain, cache, pool))

    def test_hr_only_uses_the_same_ordered_crops_without_reading_lr(self):
        self.addCleanup(random.setstate, random.getstate())
        sample = Camelyon16WSI([self.sample], {"enabled": True, "brightness": 0.15})[0]
        expected = load_hr(sample, self.root, self.index, self.key_map, self.device)
        with patch("E2E_CleanBaseline.partial_tuning.train.load_lr", side_effect=AssertionError("LR read")):
            lr, hr = load_inputs(sample, self.device, "hr", self.root, self.index, self.key_map)
        self.assertIsNone(lr)
        torch.testing.assert_close(hr, expected, rtol=0, atol=0)
        model = {"encoder": torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1)),
                 "mil": torch.nn.Identity()}
        bag, shape = forward_bag(model, lr, hr, gradient_checkpointing=False)
        self.assertEqual(shape, (8, 3))
        torch.testing.assert_close(bag, expected.mean(dim=(2, 3)).unsqueeze(0))

    def test_top6_mil_preserves_each_region_and_its_six_crops(self):
        lr = torch.tensor([[-1.0], [-2.0]])
        hr = torch.arange(12, dtype=torch.float32).reshape(12, 1)
        model = {"encoder": torch.nn.Identity(), "mil": torch.nn.Identity()}
        bag, shape = forward_bag(model, lr, hr, hr_per_region=6, gradient_checkpointing=False)
        self.assertEqual(shape, (14, 1))
        torch.testing.assert_close(bag[0, :, 0], torch.tensor(
            [-1.0, 0, 1, 2, 3, 4, 5, -2.0, 6, 7, 8, 9, 10, 11]
        ))

    def test_non_rgb_lr_retains_original_transform_order_and_size_errors(self):
        gray = self.root / "gray.png"
        Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4)).save(gray)
        params = TransformParams(True, False, 1, brightness_factor=0.8)
        path = AugmentedPath(gray, params)
        cache = FastRAMCache(1024)
        with Image.open(gray) as source:
            reference = to_tensor(apply_transform(source, params).convert("RGB")).unsqueeze(0)
        self.check_equal([reference], [load_images([path], 4, cache=cache)])
        self.check_equal([reference], [load_images([path], 4)])
        self.assertEqual(cache.stats()["cache_bytes"], 0)
        for reader in (None, cache):
            with self.assertRaisesRegex(ValueError, "no resize allowed"):
                load_images([path], 5, cache=reader)
            bad_hr = self.root / "patches" / self.index["regions"]["0"][0]["filename"]
            Image.new("RGB", (100, 256)).save(bad_hr)
            with self.assertRaisesRegex(ValueError, "Expected 256x256 HR crop"):
                self.images(self.sample, reader)


if __name__ == "__main__":
    unittest.main()
