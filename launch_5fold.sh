#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
run=${1:?Usage: bash launch_5fold.sh RUN_NAME [fit options]}
shift
for arg in "$@"; do
    case "$arg" in
        --fold|--fold=*|--run|--run=*)
            echo "The launcher uses RUN_NAME and fits all five folds." >&2
            exit 2
            ;;
    esac
done
source training_support/lock.sh
"${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.train fit --run "$run" "$@"
"${TRAIN_PYTHON:-python}" -B -u -m E2E_CleanBaseline.train test --run "$run"
