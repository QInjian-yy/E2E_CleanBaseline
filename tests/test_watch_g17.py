import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from E2E_CleanBaseline.partial_tuning.watch_g17 import complete


class WatchTests(unittest.TestCase):
    def test_requires_consistent_five_fold_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = root / "test_summary.json"
            self.assertFalse(complete(root))
            summary.write_text("{")
            self.assertFalse(complete(root))
            rows = [{"fold": i, "test": {"auc": 0.5}} for i in range(5)]
            for row in rows:
                folder = root / f"fold_{row['fold']}"
                folder.mkdir()
                metric = folder / "test_metrics.json"
                metric.write_text(json.dumps(row))
            for partial in (rows[:4], rows[:4] + [rows[0]]):
                summary.write_text(json.dumps({"folds": partial, "mean": {"auc": 0.5}}))
                self.assertFalse(complete(root))
            summary.write_text(json.dumps({"folds": rows, "mean": {"auc": 0.5}}))
            self.assertTrue(complete(root))
            metric.write_text("{}")
            self.assertFalse(complete(root))
