# Source once from the project root before starting a serial Fit/Test queue on Linux.
exec 9>>.training.lock
if ! flock -n 9; then
    echo "Another CleanBaseline session holds $PWD/.training.lock" >&2
    exit 1
fi
export E2E_BASELINE_LOCK_FD=9
