from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from E2E_CleanBaseline.data_support.ram_cache import FastRAMCache


class RAMCacheTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def image(self, name, color):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4), color=color).save(path)
        return path

    def read(self, cache, path, namespace="lr", version=None):
        with cache.get(path, (4, 4), namespace=namespace, version=version) as image:
            return image.getpixel((0, 0))

    def test_lazy_hit_and_copy_protection(self):
        path = self.image("lr.png", (1, 2, 3))
        cache = FastRAMCache(48)
        self.assertEqual(cache.stats()["cache_entries"], 0)
        with cache.get(path, (4, 4), namespace="lr") as image:
            image.putpixel((0, 0), (9, 9, 9))
        self.assertEqual(self.read(cache, path), (1, 2, 3))
        self.assertEqual(self.read(cache, path.parent / "." / path.name), (1, 2, 3))
        stats = cache.stats()
        self.assertEqual((stats["cache_hits"], stats["cache_misses"], stats["cache_bytes"]), (2, 1, 48))
        pixels, _ = next(iter(cache._entries.values()))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(pixels.shape, (4, 4, 3))
        self.assertFalse(pixels.flags.writeable)

    def test_one_lru_for_lr_and_hr(self):
        first = self.image("first.png", (1, 0, 0))
        second = self.image("second.png", (2, 0, 0))
        third = self.image("third.png", (3, 0, 0))
        cache = FastRAMCache(96)
        self.read(cache, first)
        self.read(cache, second, "hr", (0, "digest"))
        self.read(cache, first)
        self.read(cache, third, "hr", (0, "digest"))
        self.assertEqual(cache.stats()["cache_bytes"], 96)
        self.assertEqual(cache.stats()["cache_evictions"], 1)
        self.read(cache, first)
        self.read(cache, second, "hr", (0, "digest"))
        self.assertEqual(cache.stats()["cache_hits"], 2)
        self.assertEqual(cache.stats()["cache_peak_bytes"], 96)
        cache.reset_epoch_stats()
        self.assertEqual(cache.stats()["cache_evictions"], 0)
        self.assertEqual(cache.stats()["cache_entries"], 2)

    def test_oversize_and_disabled(self):
        path = self.image("oversize.png", (1, 2, 3))
        for budget in (0, 47):
            cache = FastRAMCache(budget)
            self.assertEqual(self.read(cache, path), (1, 2, 3))
            self.assertEqual(self.read(cache, path), (1, 2, 3))
            stats = cache.stats()
            self.assertEqual((stats["cache_hits"], stats["cache_misses"], stats["cache_bytes"]), (0, 2, 0))

    def test_path_namespace_fold_and_index_identity(self):
        left = self.image("a/patch.png", (1, 0, 0))
        right = self.image("b/patch.png", (2, 0, 0))
        cache = FastRAMCache(1024)
        self.assertNotEqual(self.read(cache, left), self.read(cache, right))
        for version in ((0, "one"), (1, "one"), (1, "two")):
            self.read(cache, left, "hr", version)
        self.assertEqual(cache.namespace_stats("hr")["misses"], 3)
        cache.clear_namespace("hr")
        self.assertEqual(cache.namespace_stats("hr")["bytes"], 0)
        self.assertEqual(cache.stats()["cache_entries"], 2)
        cache.clear()
        self.assertEqual(cache.stats()["cache_entries"], 0)
        self.assertEqual(cache.stats()["cache_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
