#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="$1" XFORMERS_DISABLED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
p=scripts/analysis/selective_half
d=outputs/smoothie_analysis/selective_half
for task in real syn navi davis patch; do
  /venv/smoothie/bin/python "$p/evaluate.py" "$task" "$1" > "$d/${task}_$1.log" 2>&1
done
if [[ "$1" == 1 && -e "$d/redistribution.json" && ! -e "$d/patch_extra_1.json" ]]; then
  /venv/smoothie/bin/python "$p/evaluate.py" patch_extra 1 > "$d/patch_extra_1.log" 2>&1
fi
