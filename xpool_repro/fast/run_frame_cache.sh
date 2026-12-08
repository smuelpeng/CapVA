#!/usr/bin/env bash
# Decode X-Pool's 12 'uniform' frames per video once and cache them as uint8 .npy.
# Every later script reads $FRAME_CACHE instead of the videos.
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
mkdir -p "$FRAME_CACHE"
python -I "$CODE/xpool_repro/fast/build_frame_cache.py" "$VIDEOS" "$FRAME_CACHE" --workers "${WORKERS:-16}" \
  2>&1 | tee -a "$RUNS/frame_cache_u12.log"
