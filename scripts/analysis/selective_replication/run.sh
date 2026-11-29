#!/bin/bash
set -eu
cd /workspace/SmoothIE_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XFORMERS_DISABLED=1 PYTHONUNBUFFERED=1
export SMOOTHIE_REPL_SEED="$1" CUDA_VISIBLE_DEVICES="$2"
d="outputs/smoothie_analysis/selective_replication/seed$1"
p=scripts/analysis/selective_replication
py=/venv/smoothie/bin/python
mkdir -p "$d"
for arm in verify control local global; do
  "$py" "$p/train.py" "$arm" > "$d/train_$arm.log" 2>&1
done
for task in real navi patch; do
  "$py" "$p/score.py" "$task" > "$d/eval_$task.log" 2>&1
done
