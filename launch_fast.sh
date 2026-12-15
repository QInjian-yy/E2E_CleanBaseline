#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
recipe=${1:?Usage: bash launch_fast.sh RECIPE RUN_NAME [fit options]}
run=${2:?Provide a new RUN_NAME}
shift 2
case "$recipe" in
    baseline) exec bash launch_5fold.sh "$run" --fast-runtime "$@" ;;
    optimized) exec bash optimized_v1/launch_5fold.sh "$run" --fast-runtime "$@" ;;
    partial)
        source training_support/lock.sh
        "${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.partial_tuning.train fit --run "$run" --fast-runtime "$@"
        "${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.partial_tuning.train test --run "$run"
        ;;
    rank)
        source training_support/lock.sh
        "${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank fit --run "$run" "$@"
        "${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.partial_tuning.train_hr_rank test --run "$run"
        ;;
    *) echo "Unknown recipe: $recipe" >&2; exit 2 ;;
esac
