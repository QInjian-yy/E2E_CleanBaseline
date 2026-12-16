"""Prepare the public C-group archive from completed aggregate outputs."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..prepare_official import HERE
from .selector import digest, shared


def archive(run):
    cycle = HERE / "second"
    target = cycle / run.name
    if target.exists():
        raise FileExistsError(target)
    diagnosis = run / "selector_diagnostics"
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    notes = ["# C 组 ImageNet ConvNeXt-Tiny 与病灶面积软标签", "",
             f"训练代码提交为 `{metadata['code_commit']}`。启动时间为 `{metadata['started_at']}`。",
             "本次训练独立的五折 HR 取块器，导出 Top6 坐标并诊断病灶覆盖率。", "",
             "| 折 | 实际轮数 | 最佳轮 | Train Loss | Val Loss | Region Hit@4 | Region Hit@6 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    with TemporaryDirectory(prefix=".c_archive_", dir=cycle) as staging:
        output = Path(staging) / "archive"
        output.mkdir()
        for name in ("run.json", "config.yaml"):
            copyfile(run / name, output / name)
        for name in ("fold_summary.csv", "five_fold_summary.json", "diagnosis.md"):
            copyfile(diagnosis / name, output / name)
        for fold in range(5):
            name = f"fold_{fold}"
            source, destination = run / name, output / name
            destination.mkdir()
            stats = json.loads((source / "summary.json").read_text(encoding="utf-8"))
            plan = run / "top6_plans" / f"{name}.json"
            if stats["checkpoint_sha256"] != digest(source / "selector.pt"):
                raise ValueError(f"Checkpoint hash changed for {name}")
            allowed = ("fold", "data_hashes", "reference_checkpoint_sha256", "missing_xml_wsis",
                       "unusable_xml_wsis", "train_regions", "val_regions", "positive_mass",
                       "negative_mass", "pos_weight", "pretrained", "code_commit",
                       "epochs_completed", "best_epoch", "best", "checkpoint_sha256")
            summary = {key: stats[key] for key in allowed}
            summary["top6_plan_sha256"] = digest(plan)
            shared.write_new_json(destination / "summary.json", summary)
            copyfile(source / "metrics.jsonl", destination / "metrics.jsonl")
            best = stats["best"]
            notes.append(f"| {fold} | {stats['epochs_completed']} | {stats['best_epoch']} | "
                         f"{best['train_loss']:.5f} | {best['val_loss']:.5f} | "
                         f"{best['val_hit_at_4']:.2%} | {best['val_hit_at_6']:.2%} |")
        notes.extend(["", "[五种取块方案的覆盖率比较](diagnosis.md)",
                      "[实现与实验设置](../../hr_selector_imagenet_soft/README.md)", "",
                      "C 组同时更换了预训练权重和监督标签。该比较无法分离两个变量各自的作用。", ""])
        (output / "README.md").write_text("\n".join(notes), encoding="utf-8")
        output.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    archive(parser.parse_args().run)
