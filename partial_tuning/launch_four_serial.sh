#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
base=${1:?Usage: bash partial_tuning/launch_four_serial.sh BASE_RUN [fit options]}
shift
python=${TRAIN_PYTHON:-python}
mkdir -p partial_tuning/runs
source training_support/lock.sh

run_one() {
    local suffix=$1 config=$2 run="$base-$1"
    shift 2
    local log="partial_tuning/runs/$run.log"
    echo "[$(date '+%F %T %Z')] start $run"
    "$python" -B -u -m E2E_CleanBaseline.partial_tuning.train fit \
        --run "$run" --config "partial_tuning/$config" "$@" 2>&1 | tee -a "$log"
    echo "[$(date '+%F %T %Z')] fit complete $run"
}

test_one() {
    local suffix=$1 run="$base-$1"
    shift
    local log="partial_tuning/runs/$run.log"
    echo "[$(date '+%F %T %Z')] test start $run"
    "$python" -B -u -m E2E_CleanBaseline.partial_tuning.train test \
        --run "$run" "$@" 2>&1 | tee -a "$log"
    echo "[$(date '+%F %T %Z')] complete $run"
}

run_one lr-enc2p5e6 config_lr_2p5e6.yaml "$@"
test_one lr-enc2p5e6 "$@"
run_one lr-enc1e5 config_lr_1e5.yaml "$@"
test_one lr-enc1e5 "$@"
run_one lrhr-enc2p5e6 config_lrhr_2p5e6.yaml "$@"
test_one lrhr-enc2p5e6 "$@"
run_one lrhr-enc1e5 config_lrhr_1e5.yaml "$@"
test_one lrhr-enc1e5 "$@"
echo "[$(date '+%F %T %Z')] all four experiments complete"
