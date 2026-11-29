#!/bin/bash
set -eu
cd /workspace/SmoothIE_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XFORMERS_DISABLED=1 PYTHONUNBUFFERED=1
p=scripts/analysis/selective_seed0/train.py
out=outputs/smoothie_analysis/selective_seed0
if [ ! -f "$out/calibration.json" ]; then CUDA_VISIBLE_DEVICES=0 /venv/smoothie/bin/python "$p" calibrate; fi
(CUDA_VISIBLE_DEVICES=0 /venv/smoothie/bin/python "$p" control && CUDA_VISIBLE_DEVICES=0 /venv/smoothie/bin/python "$p" global) > "$out/control_global.console" 2>&1 &
first=$!
CUDA_VISIBLE_DEVICES=1 /venv/smoothie/bin/python "$p" local > "$out/local.console" 2>&1 &
second=$!
wait "$first"
wait "$second"
