#!/usr/bin/env bash
# X-Pool MSR-VTT 9K, upstream README command, single GPU batch 32; cached frames + GPU eval.
# usage: run_fast.sh EXP_NAME [SEED]
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
exp=${1:?exp name}; seed=${2:-24}
mkdir -p "$R/fast/outputs"
exec > >(tee -a "$R/fast/$exp.log") 2>&1
python "$CODE/xpool_repro/fast/launch_fast.py" "$XPOOL" train.py --exp_name="$exp" --output_dir="$R/fast/outputs" \
  --no_tensorboard --videos_dir="$VIDEOS" \
  --batch_size=32 --noclip_lr=3e-5 --transformer_dropout=0.3 --huggingface \
  --dataset_name=MSRVTT --msrvtt_train_file=9k --seed="$seed" --num_workers=${WORKERS:-16}
