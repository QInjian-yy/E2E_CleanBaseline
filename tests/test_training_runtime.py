from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from PIL import Image
import torch
from torch import nn
import yaml

from E2E_CleanBaseline import train
from E2E_CleanBaseline.data_support.augmentation import AugmentedPath, TransformParams
from E2E_CleanBaseline.training_support.lock import training_lock
from E2E_CleanBaseline.training_support.performance import TrainingRuntime
from E2E_CleanBaseline.training_support.runtime_config import cache_limit, load_runtime_config


CPU = torch.device("cpu")


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf8").splitlines()]


class TinyEncoder(nn.Linear):
    embed_dim = 4

    def forward(self, x):
        return super().forward(x[:, :, 0, 0])


class TinyMIL(nn.Linear):
    def forward(self, x):
        return super().forward(x.mean(dim=1))


class RuntimeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "Bash required")
    def test_fast_launcher_reaches_recipe_dispatch(self):
        result = subprocess.run(
            ["bash", str(train.HERE / "launch_fast.sh"), "unsupported", "smoke_run"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Unknown recipe: unsupported", result.stderr)

    def test_all_archived_yaml_uses_legacy_runtime(self):
        for path in (train.HERE / "first").glob("*/run.json"):
            config = json.loads(path.read_text(encoding="utf-8"))["config"]
            with self.subTest(run=path.parent.name):
                resolved = load_runtime_config(config)
                self.assertEqual(cache_limit(resolved), 0)
                self.assertIs(resolved["gradient_checkpointing"], True)
                self.assertEqual(resolved["encoder_chunk_size"], config.get("encoder_chunk_size"))
                self.assertEqual(resolved["augmentation_threads"], 1)
        defaults = load_runtime_config({}, fast=True)
        self.assertGreater(defaults["augmentation_threads"], 1)
        self.assertEqual(load_runtime_config({"augmentation_threads": 1}, fast=True)["augmentation_threads"], 1)
        self.assertEqual(cache_limit(defaults), 12_884_901_888)
        self.assertIs(defaults["gradient_checkpointing"], False)
        self.assertIsNone(defaults["encoder_chunk_size"])
        override = load_runtime_config({"data_cache": {"enabled": False}, "encoder_chunk_size": 4,
                                        "gradient_checkpointing": True}, fast=True)
        self.assertEqual(cache_limit(override), 0)
        self.assertEqual(override["encoder_chunk_size"], 4)
        self.assertIs(override["gradient_checkpointing"], True)
        for invalid in ({"augmentation_threads": 0}, {"augmentation_threads": True}, {"augmentation_threads": 1.5},
                        {"data_cache": []}, {"data_cache": {"max_gib": 0}},
                        {"data_cache": {"max_gib": float("inf")}}, {"data_cache": {"extra": 1}},
                        {"data_cache": {"clear_hr_between_folds": False}},
                        {"encoder_chunk_size": True}, {"gradient_checkpointing": "false"}, {"data_cach": {}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_runtime_config(invalid, recipe_keys=set())

    def test_augmentation_worker_error_reaches_trainer_and_closes_pool(self):
        config = load_runtime_config({"precision": "fp32", "augmentation_threads": 2}, fast=True)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            folder = Path(folder)
            path = folder / "x.png"
            Image.new("RGB", (512, 512)).save(path)
            phase = TrainingRuntime(folder, "fit", CPU, config, "all")
            with self.assertRaisesRegex(RuntimeError, "transform failed"), phase as runtime:
                pool = runtime.augmentation_pool
                runtime.begin_epoch()
                with patch("E2E_CleanBaseline.data_support.wsi_data.apply_transform",
                           side_effect=RuntimeError("transform failed")):
                    sample = {"lr_paths": [AugmentedPath(path, TransformParams(True, False, 0))]}
                    runtime.prepare("lr", train.load_lr, sample, CPU)
            with self.assertRaises(RuntimeError):
                pool.submit(int, 1)
            start, end = rows(folder / "fit_resources.jsonl")
            self.assertEqual(start["augmentation_threads"], 2)
            self.assertTrue(end["failed"])
            self.assertEqual(end["cache_bytes"], 0)

    def test_fold_lifecycle_and_interrupt_release(self):
        config = load_runtime_config({"precision": "fp32"}, fast=True)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            folder = Path(folder)
            path = folder / "example.png"
            Image.new("RGB", (4, 4)).save(path)
            phase = TrainingRuntime(folder, "fit", CPU, config, "all")
            with self.assertRaises(KeyboardInterrupt), phase as runtime:
                cache = runtime.cache
                for i in range(2):
                    with runtime.fold(i):
                        for epoch in range(2):
                            runtime.begin_epoch()
                            with cache.get(path, (4, 4), namespace="lr"):
                                pass
                            with cache.get(path, (4, 4), namespace="hr", version=(i, "sha")):
                                pass
                            self.assertIs(cache, runtime.cache)
                            self.assertEqual(cache.stats()["cache_hits"], 2 if epoch else i)
                            self.assertEqual(cache.stats()["cache_entries"], 2)
                        refs = {key[0]: weakref.ref(value[0]) for key, value in cache._entries.items()}
                        if i == 1:
                            raise KeyboardInterrupt()
                    self.assertIsNone(refs["hr"]())
                    self.assertIsNotNone(refs["lr"]())
            self.assertTrue(all(ref() is None for ref in refs.values()))
            self.assertEqual(runtime.cache.stats()["cache_bytes"], 0)
            self.assertEqual(runtime.cache.stats()["cache_entries"], 0)
            release = rows(folder / "fit_resources.jsonl")[-1]
            self.assertEqual(release["event"], "phase_release")
            self.assertTrue(release["failed"])
            test = TrainingRuntime(folder, "test", CPU, config, "all")
            self.assertIsNot(test.cache, phase.cache)
            with test:
                self.assertEqual(test.cache.stats()["cache_entries"], 0)
                with test.cache.get(path, (4, 4), namespace="lr"):
                    pass
            self.assertEqual(rows(folder / "test_resources.jsonl")[-1]["cache_bytes"], 0)

    def test_real_fit_test_entrypoints_and_val_best_checkpoint(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            folder = Path(folder)
            samples, split = {}, {}
            for part in ("train", "val", "test"):
                split[part] = []
                for label in (0, 1):
                    slide = f"{part}{label}"
                    file = folder / f"{slide}.png"
                    Image.new("RGB", (512, 512), (label * 255, 100, 50)).save(file)
                    samples[slide] = {"slide_id": slide, "label": label, "n_regions": 1,
                                      "lr_paths": [file], "hr_paths": [None]}
                    split[part].append(slide)
            config = yaml.safe_load(train.CONFIG.read_text(encoding="utf-8"))
            config.update(epochs=2, precision="fp32", augmentation={"enabled": True}, augmentation_threads=2)
            yaml_path = folder / "config.yaml"
            yaml_path.write_text(yaml.safe_dump(config), encoding="utf8")
            args = SimpleNamespace(config=yaml_path, device="cpu", fold=0, fast_runtime=True)
            run = folder / "new"
            model = lambda *a, **kw: nn.ModuleDict({"encoder": TinyEncoder(3, 4), "mil": TinyMIL(4, 2)})
            with patch.object(train, "load_protocol", return_value=SimpleNamespace(folds={0: split})), \
                 patch.object(train, "load_data", return_value=(samples, {})), \
                 patch.object(train, "build_model", side_effect=model):
                train.fit_run(args, run)
                self.assertFalse((run / "fold_0" / "test_predictions.csv").exists())
                train.test_run(args, run)
            epochs = rows(run / "fold_0" / "epochs.jsonl")
            self.assertEqual(json.loads((run / "run.json").read_text())["config"]["augmentation_threads"], 2)
            self.assertEqual(epochs[0]["performance"]["augmentation_threads"], 2)
            self.assertEqual([row["performance"]["cache_misses"] for row in epochs], [4, 0])
            self.assertEqual([row["performance"]["cache_hits"] for row in epochs], [0, 4])
            self.assertEqual(epochs[1]["performance"]["cache_entries"], 4)
            self.assertFalse(epochs[1]["performance"]["gradient_checkpointing_active"])
            best = max(epochs, key=lambda row: row["val"]["auc"])
            actual = torch.load(run / "fold_0" / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual((actual["epoch"], actual["val_auc"]), (best["epoch"], best["val"]["auc"]))
            self.assertTrue((run / "fold_0" / "best_val_predictions.csv").is_file())
            test = json.loads((run / "fold_0" / "test_metrics.json").read_text(encoding="utf8"))
            self.assertEqual(test["performance"]["cache_misses"], 2)
            self.assertEqual(test["performance"]["cache_entries"], 2)
            for phase in ("fit", "test"):
                self.assertEqual(rows(run / f"{phase}_resources.jsonl")[-1]["cache_entries"], 0)

    @patch.dict(os.environ)
    def test_independent_process_exit_and_project_lock(self):
        os.environ.pop("E2E_BASELINE_LOCK_FD", None)
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder / "x.png"
            Image.new("RGB", (4, 4)).save(path)
            command = [sys.executable, "-B", "-c", """
import os
from pathlib import Path
import sys
from E2E_CleanBaseline.data_support.ram_cache import FastRAMCache
from E2E_CleanBaseline.training_support.lock import training_lock
with training_lock(Path(sys.argv[1])):
    cache = FastRAMCache(48)
    assert cache.stats()['cache_bytes'] == 0
    with cache.get(sys.argv[2], (4, 4), namespace='lr'):
        assert cache.stats()['cache_bytes'] == 48
    # Model an exit that cannot run the context manager cleanup.
    os._exit(0)
""", str(folder), str(path)]
            with training_lock(folder):
                blocked = subprocess.run(command, text=True, capture_output=True, timeout=20)
                self.assertNotEqual(blocked.returncode, 0)
                self.assertIn("Another CleanBaseline session", blocked.stderr)
            for _ in range(2):
                subprocess.run(command, check=True, timeout=20)
            self.assertEqual(set(p.name for p in folder.iterdir()), {"x.png", ".training.lock"})


if __name__ == "__main__":
    unittest.main()
