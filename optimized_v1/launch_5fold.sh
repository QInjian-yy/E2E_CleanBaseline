#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run=${1:?Usage: bash optimized_v1/launch_5fold.sh RUN_NAME [fit options]}
shift
source training_support/lock.sh
"${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.optimized_v1.train fit "$run" "$@"
"${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.optimized_v1.train test "$run"
