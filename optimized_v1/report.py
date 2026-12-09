"""Show the validation AUC and both sets of outer-test metrics from a completed run."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run name under optimized_v1/runs")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "runs" / args.run / "test_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    keys = ("auc", "acc", "bacc", "sensitivity", "specificity", "precision", "f1")

    def values(metrics):
        return "".join(f"{metrics[key]:>13.4f}" for key in keys)

    print(path)
    print(f"Val AUC  {summary['val_auc']['mean']:.6f} ± {summary['val_auc']['std']:.6f}")
    for mode in ("fixed_0_5", "dynamic"):
        print(f"\nTest {mode}")
        print(f"{'Fold':<6}{'Epoch':>7}{'Val AUC':>10}{'Threshold':>11}"
              + "".join(f"{key.upper():>13}" for key in keys))
        for row in summary["folds"]:
            threshold = 0.5 if mode == "fixed_0_5" else row["decision_threshold"]
            print(f"{row['fold']:<6}{row['best_epoch']:>7}{row['val_auc']:>10.4f}{threshold:>11.4f}"
                  + values(row["test"][mode]))
        print(f"{'Mean':<34}" + values(summary["mean"][mode]))
        print(f"{'Std':<34}" + values(summary["std"][mode]))


if __name__ == "__main__":
    main()
