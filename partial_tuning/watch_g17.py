"""One-shot G17 completion gate. Run from the GPU checkout using the staged script."""

import json
import math
from pathlib import Path
import subprocess
import sys
import time


def complete(folder):
    try:
        summary = json.loads((folder / "test_summary.json").read_text())
        rows = summary["folds"]
        if [r["fold"] for r in rows] != list(range(5)):
            return False
        for row in rows:
            metrics = folder / f"fold_{row['fold']}" / "test_metrics.json"
            if row != json.loads(metrics.read_text()) or not math.isfinite(row["test"]["auc"]):
                return False
        return math.isclose(summary["mean"]["auc"], sum(r["test"]["auc"] for r in rows) / 5,
                            abs_tol=1e-12)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def idle():
    import fcntl

    with Path(".training.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                args = cmdline.read_bytes().split(b"\0")
            except OSError:
                continue
            if any(a.startswith(b"E2E_CleanBaseline.") for a in args) and ({b"fit", b"test"} & set(args)):
                return False
        return not subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
        ).strip()


def main():
    import fcntl

    reference, revision = sys.argv[1:]
    stage = Path(__file__).resolve().parent
    folder = Path("partial_tuning/runs") / reference
    lock = (stage / "watch.lock").open("a+b")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = stage / "launched.txt"
    if marker.exists():
        raise RuntimeError(f"Already launched {marker.read_text()}")
    print(time.ctime(), "Waiting for all five Test folds and GPU release", reference, flush=True)
    while not complete(folder) or not idle():
        time.sleep(5)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"g18_film_seed2_{stamp}"
    log = folder.parent / f"{name}.screen.log"
    print(time.ctime(), "Starting", name, revision, log, flush=True)
    subprocess.run(["screen", "-dmS", name, "bash", str(stage / "launch_g18.sh"),
                    reference, revision, stamp], check=True)
    for _ in range(15):
        if log.is_file() and log.stat().st_size:
            marker.write_text(name + "\n")
            print(time.ctime(), "Screen log opened", log, flush=True)
            return
        time.sleep(1)
    raise RuntimeError("G18 did not open its log")


if __name__ == "__main__":
    main()
