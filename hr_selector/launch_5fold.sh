#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
output=${1:?Pass a new absolute output directory}
annotations=${2:?Pass the CAMELYON16 XML archive}
python=${TRAIN_PYTHON:-python}
test -r "$annotations"
mountpoint -q /data
source training_support/lock.sh
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$gpu_processes" ]]; then
    printf 'CUDA compute processes are active: %s\n' "$gpu_processes" >&2
    exit 1
fi
mkdir "$output"
for fold in 0 1 2 3 4; do
    printf '[%s] Selector fold %s start\n' "$(date -Is)" "$fold"
    "$python" -B -u -m E2E_CleanBaseline.hr_selector.selector train \
        --fold "$fold" --annotations "$annotations" --output "$output/fold_$fold" \
        2>&1 | tee "$output/fold_$fold.log"
done
printf '[%s] All five EUPE selector folds complete\n' "$(date -Is)"
