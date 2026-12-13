#!/usr/bin/env bash
# Monitor the detached sweeps from the repository root, then run refinement.
set -euo pipefail

uv_bin=${1:?Pass the absolute uv path}
windows_user=${2:?Pass the Windows notification recipient}
gpu_unit=${3:?Pass the CUDA sweep service name}
forest_unit=${4:?Pass the forest sweep service name}

notify() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$1"
    if ! /mnt/c/WINDOWS/System32/msg.exe "$windows_user" /time:8 "$1"; then
        printf '%s\n' 'Windows could not deliver the notification.' >&2
    fi
}

# Each TSV includes its header. A finished process can leave a partial table.
units=("$gpu_unit" "$forest_unit")
names=("XGBoost CUDA" "Random Forest and boosting")
results=(autoresearch/xgboost-results-cuda.tsv autoresearch/forest-boosting-results.tsv)
expected=(66 177)
finished=(0 0)
failed=0
next_heartbeat=$((SECONDS + 1800))

notify 'Mineria autoresearch is running. CUDA and Random Forest sweeps are active.'
while (( ! finished[0] || ! finished[1] )); do
    for i in "${!units[@]}"; do
        if (( finished[i] )) || systemctl --user is-active --quiet "${units[i]}"; then
            continue
        fi
        finished[i]=1
        rows=0
        if [[ -f ${results[i]} ]]; then
            rows=$(wc -l < "${results[i]}")
        fi
        if (( rows == expected[i] )); then
            notify "Mineria autoresearch: ${names[i]} sweep finished."
        else
            failed=1
            notify "Mineria autoresearch: ${names[i]} stopped with an incomplete results table. See its run log."
        fi
    done
    if (( SECONDS >= next_heartbeat )); then
        printf '%s Waiting for active sweeps. CUDA done=%s, forest done=%s.\n' \
            "$(date --iso-8601=seconds)" "${finished[0]}" "${finished[1]}"
        next_heartbeat=$((SECONDS + 1800))
    fi
    if (( ! finished[0] || ! finished[1] )); then
        sleep 15
    fi
done

if (( failed )); then
    notify 'Mineria autoresearch: refinement is blocked by an incomplete sweep.'
    exit 1
fi

notify 'Mineria autoresearch: all sweeps finished. Refining the development-CV winner.'
if "$uv_bin" run --locked --extra xgboost python -u autoresearch/refine.py; then
    notify 'Mineria autoresearch: refinement finished. Results are in autoresearch/refine-results.tsv.'
else
    notify 'Mineria autoresearch: refinement failed. See autoresearch/refine-run.log.'
    exit 1
fi
