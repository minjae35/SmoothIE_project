#!/usr/bin/env bash
# Default command is the gated two-rank preflight. A production launcher can
# be passed as argv and keeps ownership of its own data, quality and budget gates.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$script_dir")
session=smoothie-formation-v3
export PYTHONPATH="$root/src:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${FORMATION_PYTHON:-/venv/smoothie/bin/python}

if [[ ${1:-} == --inside ]]; then
    shift
    cd "$root"
    export SMOOTHIE_FORMATION_PHASE=train
    folder="$root/outputs/smoothie_analysis/formation_ssl_v3"
    telemetry=$(mktemp "$folder/gpu_usage_XXXXXXXX.csv")
    export SMOOTHIE_FORMATION_TELEMETRY="${telemetry%.csv}"
    printf 'GPU samples: %s\n' "$telemetry"
    nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 1 >"$telemetry" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    "$@"
    exit
fi

if (( $# == 0 )); then
    set -- "$python_bin" "$script_dir/formation_preflight.py"
fi
# Check before creating a session or starting telemetry. The actual launcher
# also rechecks its locks before reserving any GPU time.
(cd "$root" && "$python_bin" -c 'from formation_preflight import locked_inputs; locked_inputs()')
tmux new-session -d -s "$session" -c "$root" bash "$script_dir/formation_tmux.sh" --inside "$@"
printf 'Attach with: tmux attach -t %s\n' "$session"
