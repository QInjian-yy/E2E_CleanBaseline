#!/usr/bin/env bash
# Executed from the GPU checkout by watch_g17.py, with a staged incremental Git bundle.
set -euo pipefail
reference=${1:?G17 run}
revision=${2:?G18 commit}
stamp=${3:?Beijing timestamp}
stage=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
run="eupe_abmilx_lrhr_rank_film_g18_seed2_$stamp"
exec >"partial_tuning/runs/g18_film_seed2_$stamp.screen.log" 2>&1
trap 'echo "[$(date -Is)] G18 exit=$? line=$LINENO"' EXIT
echo "[$(date -Is)] $run reference=$reference revision=$revision"
source training_support/lock.sh
test -s "partial_tuning/runs/$reference/test_summary.json"
test ! -e "partial_tuning/runs/$run"
mountpoint -q /data
df -h . /data
free -h
nvidia-smi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
gpu_free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[[ -z "$apps" && "$gpu_free" -ge 12288 ]]
awk '/^MemAvailable:/ {exit ($2 < 16*1024*1024)}' /proc/meminfo
[[ $(git branch --show-current) == main ]]
[[ $(git rev-parse HEAD) == a231ca3393770f5f3918e8d44df1648219f4a48d ]]
git diff --quiet HEAD --
git fetch --no-tags "$stage/g18.bundle" refs/heads/main
[[ $(git rev-parse FETCH_HEAD) == "$revision" ]]
git merge --ff-only "$revision"
[[ $(git rev-parse HEAD) == "$revision" ]]
echo "[$(date -Is)] verified commit $revision"
[[ $(git -C official/eupe rev-parse HEAD) == f6cdf04d82b97009941a27e9bed3ca17ac7e0366 ]]
git -C official/eupe diff --quiet HEAD --
sha256sum -c "$stage/abmilx.sha256"
export PYTHONPATH="$PWD/..:/data/cleanbaseline_hr_rank/geometry${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
python=/home/ubuntu/miniconda3/envs/wsi/bin/python
args=(--config partial_tuning/config_g18.yaml --annotations /data/cleanbaseline_hr_rank/lesion_annotations.zip
      --device cuda:0 --data-root /data/CAMELYON16)
"$python" -B -u -m E2E_CleanBaseline.partial_tuning.preflight_g18 --reference "partial_tuning/runs/$reference" "${args[@]}"
echo "[$(date -Is)] Fit $run"
"$python" -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank fit --run "$run" "${args[@]}"
echo "[$(date -Is)] Test $run"
"$python" -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank test --run "$run"
