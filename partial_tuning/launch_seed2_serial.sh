#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
stamp=${1:?Usage: bash partial_tuning/launch_seed2_serial.sh QUEUE_TIMESTAMP}
python=${TRAIN_PYTHON:-python}
runs=partial_tuning/runs
mkdir -p "$runs"
source training_support/lock.sh

run_experiment() {
    local run=$1 config=$2
    local folder="$runs/$run" log="$runs/$run.log" gpu_processes
    if [[ -e "$folder" || -e "$log" ]]; then
        printf 'Run already exists: %s\n' "$run" >&2
        return 1
    fi

    mountpoint -q /data
    gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$gpu_processes" ]]; then
        printf 'CUDA compute processes are still active: %s\n' "$gpu_processes" >&2
        return 1
    fi
    free -h
    nvidia-smi --query-gpu=memory.total,memory.free --format=csv

    printf '[%s] Fit start %s\n' "$(date -Is)" "$run" | tee -a "$log"
    "$python" -B -u -m E2E_CleanBaseline.partial_tuning.train fit \
        --run "$run" --config "partial_tuning/$config" --fast-runtime \
        --device cuda:0 --data-root /data/CAMELYON16 2>&1 | tee -a "$log"
    printf '[%s] Test start %s\n' "$(date -Is)" "$run" | tee -a "$log"
    "$python" -B -u -m E2E_CleanBaseline.partial_tuning.train test \
        --run "$run" --data-root /data/CAMELYON16 2>&1 | tee -a "$log"
    test -s "$folder/test_summary.json"
    printf '[%s] Fit and Test complete %s\n' "$(date -Is)" "$run" | tee -a "$log"
}

run_experiment "eupe_abmilx_lrhr_enc5e6_fast_g10_seed2_$stamp" config_lrhr_5e6_seed2.yaml
run_experiment "eupe_abmilx_hr_enc5e6_fast_g11_seed2_$stamp" config_hr_5e6_seed2.yaml
