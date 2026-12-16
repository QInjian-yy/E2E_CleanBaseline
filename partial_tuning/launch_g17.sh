#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
stamp=${1:?Pass the Beijing timestamp as YYYYMMDD_HHMMSS}
[[ "$stamp" =~ ^[0-9]{8}_[0-9]{6}$ ]]
run="eupe_abmilx_lrhr_rank_enc5e6_fast_g17_seed2_$stamp"
annotations=/data/cleanbaseline_hr_rank/lesion_annotations.zip
test -r "$annotations"
mountpoint -q /data
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$gpu_processes" ]]; then
    printf 'CUDA compute processes are active: %s\n' "$gpu_processes" >&2
    exit 1
fi

export TRAIN_PYTHON=${TRAIN_PYTHON:-/home/ubuntu/miniconda3/envs/wsi/bin/python}
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
printf '[%s] G17 Fit and Test, code %s\n' "$(date -Is)" "$(git rev-parse HEAD)"
exec bash launch_fast.sh rank "$run" --config partial_tuning/config_lrhr_5e6_seed2.yaml \
    --annotations "$annotations" --device cuda:0 --data-root /data/CAMELYON16
