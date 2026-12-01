#!/usr/bin/env bash
# The policy is required because the written design and warm-start audit differ.
set -euo pipefail
case "${1:-}" in
    initial|parent) policy=$1 ;;
    *)
        echo 'Usage: launch.sh parent|initial' >&2
        exit 2
        ;;
esac
cd "$(dirname "$0")/../../.."
repo=$PWD
session=smoothie-vsr3
out=outputs/vsr_v3
mkdir -p "$out"
if ! tmux has-session -t "=$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n monitor -c "$repo"
fi
if tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq run; then
    echo 'The supervisor already has a tmux window. Check its status before resuming.'
    exit 1
fi
if ! tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq progress; then
    touch "$out/vsr.console.log" "$out/geometry_control.console.log"
    pane=$(tmux new-window -dP -F '#{pane_id}' -t "$session" -n progress -c "$repo" \
        "tail -c 2048 -F $out/vsr.console.log")
    tmux split-window -v -d -t "$pane" -c "$repo" \
        "tail -c 2048 -F $out/geometry_control.console.log"
fi
tmux new-window -d -t "$session" -n run -c "$repo" "set -o pipefail; PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /venv/smoothie/bin/python -u scripts/analysis/vsr_v3/driver.py $policy 2>&1 | tee -a outputs/vsr_v3/driver.log"
tmux select-window -t "$session:progress"
echo "tmux attach -t $session"
