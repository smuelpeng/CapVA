# Shared environment for every run script. Source it, don't execute it.
#   CODE   this repository
#   RUNS   where runs write checkpoints, features and score matrices (CAPVA_RUNS)
#   XPOOL  X-Pool clone, commit bc88718 (CAPVA_XPOOL)
#   CAPS   caption files (CAPVA_CAPTIONS)
# Set VIDEOS to the MSR-VTT video directory and CLIP_SNAPSHOT to local CLIP ViT-B/32
# weights (or leave it unset to download openai/clip-vit-base-patch32).
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CAPVA_RUNS=${CAPVA_RUNS:-$CODE/runs}
export CAPVA_XPOOL=${CAPVA_XPOOL:-$CODE/third_party/xpool}
export CAPVA_CAPTIONS=${CAPVA_CAPTIONS:-$CODE/captions}
RUNS=$CAPVA_RUNS; XPOOL=$CAPVA_XPOOL; CAPS=$CAPVA_CAPTIONS
O=$RUNS/capva-opt        # outputs of capva/
R=$RUNS/xpool-repro      # outputs of xpool_repro/
export FRAME_CACHE=${FRAME_CACHE:-$RUNS/frame_cache_u12}
export VIDEOS=${VIDEOS:-$RUNS/MSRVTT/videos}
export PYTHONPATH=$CODE/capva${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$O" "$R"
