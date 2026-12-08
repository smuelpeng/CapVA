#!/usr/bin/env bash
# Caption-branch baseline re-selected on dev (same recipe as the 51.07 branch: 5 epochs, lr 3e-5).
# Writes $CAPVA_RUNS/capva-opt/heads/capbase/{cap_pool.pt, dev_caption_sims.pt} for the module runs.
set -euo pipefail
. "$(dirname "$(dirname "$(readlink -f "$0")")")/env.sh"
mkdir -p "$O/heads/capbase"
cd "$CODE/capva"
python train_heads.py --mode capbase --frozen "$O/feats/frozen_captions.pt" --epochs 5 \
  --out "$O/heads/capbase" 2>&1 | tee "$O/heads/capbase/run.log"
