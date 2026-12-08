#!/usr/bin/env bash
# Frozen attention-pool caption branch over three caption sets. Protocol: epoch chosen on the
# 1,000-video dev split, fusion weight 0.27, same X-Pool checkpoints, so the sets compare directly.
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
NEW=$CAPS/msrvtt.qwen3-30b.v2.jsonl.gz
VID_SIMS=${VID_SIMS:-$R/fusion/video_sims_final_seed24.pt}
ALL11=scene_summary,characters_summary,objects_summary,event_summary,actions_summary,text_summary,emotions_summary,sensory_audio_summary,presentation_style_summary,narrative_summary,overall_summary
Q="--extra $CAPS/msrvtt.qwen25.search.jsonl.gz --extra $CAPS/msrvtt.qwen3.temporal.jsonl.gz"
declare -A SETS=(
  [new30b]="--fields none --extra $NEW"
  [qwen8_new30b]="--fields none $Q --extra $NEW"
  [all11_qwen8_new30b]="--fields $ALL11 $Q --extra $NEW"
)
for name in new30b qwen8_new30b all11_qwen8_new30b; do
  out=$R/capbranch/src_$name; mkdir -p "$out"
  {
    python "$CODE/xpool_repro/capbranch/train_cap_branch.py" --xpool "$XPOOL" \
      --captions "$CAPS/msrvtt.paper.s3.jsonl.gz" --clip "${CLIP_SNAPSHOT:-openai/clip-vit-base-patch32}" \
      --out "$out" --seed 24 ${SETS[$name]}
    python "$CODE/xpool_repro/fusion/fuse.py" "$VID_SIMS" "$out/caption_sims_1ka.pt" "$out/fused_seed24.json"
  } 2>&1 | grep --line-buffered -v "Loading weights" | tee -a "$out/run.log"
done
# three-seed fusion (final model_best of fast seeds 24/0/42)
python "$CODE/xpool_repro/fusion/fuse_seeds.py" \
  new30b=$R/capbranch/src_new30b/caption_sims_1ka.pt \
  qwen8_new30b=$R/capbranch/src_qwen8_new30b/caption_sims_1ka.pt \
  all11_qwen8_new30b=$R/capbranch/src_all11_qwen8_new30b/caption_sims_1ka.pt \
  2>&1 | tee "$R/capbranch/new30b_seeds.txt"
