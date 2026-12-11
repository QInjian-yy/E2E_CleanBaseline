"""Process-local LRU of decoded RGB pixels. Callers own all image transforms."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
import os

import numpy as np
from PIL import Image


class FastRAMCache:
    """One byte budget across namespaces. A zero budget counts reads without retaining pixels."""

    def __init__(self, limit_bytes):
        if type(limit_bytes) is not int or limit_bytes < 0:
            raise ValueError("limit_bytes must be a nonnegative integer")
        self.limit_bytes = limit_bytes
        self._entries = OrderedDict()
        self._bytes = 0
        self._namespace_bytes = Counter()
        self._run_peak = 0
        self.reset_epoch_stats()

    def reset_epoch_stats(self):
        self._hits, self._misses = Counter(), Counter()
        self._evictions = 0
        self._peak = self._bytes

    def _drop(self, key):
        pixels, _ = self._entries.pop(key)
        self._bytes -= pixels.nbytes
        self._namespace_bytes[key[0]] -= pixels.nbytes

    def clear_namespace(self, namespace):
        for key in tuple(self._entries):
            if key[0] == namespace:
                self._drop(key)
        self._namespace_bytes.pop(namespace, None)

    def clear(self):
        self._entries.clear()
        self._namespace_bytes.clear()
        self._bytes = 0

    @contextmanager
    def get(self, path, size, *, namespace, version=None, preserve_mode=False):
        """Yield a temporary PIL image. Size is (width, height), version scopes source revisions.

        Legacy readers that transform before RGB conversion use preserve_mode=True.
        In that case, non-RGB sources follow the original reader without caching.
        """
        key = None
        if self.limit_bytes:
            key = (namespace, version, tuple(size), os.path.normcase(os.path.realpath(path)))
        entry = self._entries.get(key)
        if entry is not None and (entry[1] or not preserve_mode):
            self._hits[namespace] += 1
            self._entries.move_to_end(key)
            with Image.fromarray(entry[0]) as image:
                yield image
            return

        self._misses[namespace] += 1
        with Image.open(path) as source:
            rgb = source.mode == "RGB"
            image = source if rgb or preserve_mode else source.convert("RGB")
            if key is not None and source.size == tuple(size) and (rgb or not preserve_mode):
                nbytes = source.width * source.height * 3
                if nbytes <= self.limit_bytes:
                    while self._bytes + nbytes > self.limit_bytes:
                        self._drop(next(iter(self._entries)))
                        self._evictions += 1
                    # Pillow's array interface owns immutable bytes. No live Image is stored.
                    pixels = np.asarray(image, dtype=np.uint8)
                    pixels.setflags(write=False)
                    self._entries[key] = (pixels, rgb)
                    self._bytes += pixels.nbytes
                    self._namespace_bytes[namespace] += pixels.nbytes
                    self._peak = max(self._peak, self._bytes)
                    self._run_peak = max(self._run_peak, self._bytes)
            yield image

    def stats(self):
        hits, misses = sum(self._hits.values()), sum(self._misses.values())
        return {
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": hits / (hits + misses) if hits + misses else 0.0,
            "cache_bytes": self._bytes,
            "cache_peak_bytes": self._peak,
            "cache_run_peak_bytes": self._run_peak,
            "cache_limit_bytes": self.limit_bytes,
            "cache_entries": len(self._entries),
            "cache_evictions": self._evictions,
        }

    def namespace_stats(self, namespace):
        hits, misses = self._hits[namespace], self._misses[namespace]
        return {"hits": hits, "misses": misses,
                "hit_rate": hits / (hits + misses) if hits + misses else 0.0,
                "bytes": self._namespace_bytes[namespace]}


@contextmanager
def open_image(path, size, *, cache=None, namespace, version=None, preserve_mode=False):
    """Share the same reader between cached callers and callers without a cache."""
    if cache is not None:
        with cache.get(path, size, namespace=namespace, version=version, preserve_mode=preserve_mode) as image:
            yield image
    else:
        with Image.open(path) as image:
            yield image if preserve_mode else image.convert("RGB")
