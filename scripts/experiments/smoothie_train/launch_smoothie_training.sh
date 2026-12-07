#!/bin/bash
# Detached 25-epoch run. SSH can drop; tmux keeps the process.
# Do not start this until the training configuration is approved.
set -euo pipefail
cd /workspace/SmoothIE_project
mkdir -p outputs/smoothie_train
if tmux has-session -t smoothie-training 2>/dev/null; then
  echo "tmux session smoothie-training already exists"
  echo "attach: tmux attach -t smoothie-training"
  exit 1
fi
tmux new-session -d -s smoothie-training \
  "bash -lc 'source /opt/miniforge3/etc/profile.d/conda.sh && conda activate smoothie && cd /workspace/SmoothIE_project && PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 torchrun --standalone --nproc_per_node=2 scripts/experiments/smoothie_train/train_smoothie.py --stage train 2>&1 | tee -a outputs/smoothie_train/console.log'"
echo "started detached session smoothie-training"
echo "attach: tmux attach -t smoothie-training"
echo "log: tail -f outputs/smoothie_train/train.log"
