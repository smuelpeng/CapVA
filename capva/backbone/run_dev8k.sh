#!/usr/bin/env bash
# X-Pool backbone on 8K training videos, model_best chosen on the 1K dev split (not 1K-A).
# Hyperparameters identical to xpool_repro/fast/run_fast.sh (upstream README command, batch 32).
# usage: run_dev8k.sh [EXP_NAME] [SEED]
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
exp=${1:-dev8k_seed24}; seed=${2:-24}
mkdir -p "$O/backbone/outputs"
exec > >(tee -a "$O/backbone/$exp.log") 2>&1
python "$CODE/capva/backbone/launch_dev8k.py" "$XPOOL" train.py --exp_name="$exp" --output_dir="$O/backbone/outputs" \
  --no_tensorboard --videos_dir="$VIDEOS" \
  --batch_size=32 --noclip_lr=3e-5 --transformer_dropout=0.3 --huggingface \
  --dataset_name=MSRVTT --msrvtt_train_file=9k --seed="$seed" --num_workers=${WORKERS:-16}
