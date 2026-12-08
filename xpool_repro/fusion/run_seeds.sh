#!/usr/bin/env bash
# 1K-A video score matrices from the final model_best of fast seeds 24/0/42 (upstream
# selection rule: best 5-point window). Inference only; used to re-check caption fusion
# across seeds instead of a single checkpoint.
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
mkdir -p "$R/fusion"
for seed in 24 0 42; do
  tag=final_seed$seed
  SIMS_DUMP=$R/fusion/video_sims_$tag.pt python "$CODE/xpool_repro/fast/launch_fast.py" "$XPOOL" test.py \
    --exp_name=fast_seed$seed --output_dir="$R/fast/outputs" --tb_log_dir=/tmp/tb --no_tensorboard \
    --videos_dir="$VIDEOS" --batch_size=32 --huggingface --load_epoch=-1 --dataset_name=MSRVTT \
    --msrvtt_train_file=9k --num_workers=${WORKERS:-16} 2>&1 | grep -v "Loading weights" | tee "$R/fusion/$tag.log"
done
