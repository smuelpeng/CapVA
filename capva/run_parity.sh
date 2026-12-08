#!/usr/bin/env bash
# Export features of the three 9K X-Pool checkpoints + frozen-CLIP caption features,
# then rebuild the 51.07 baseline from them and compare with the saved score matrices.
set -euo pipefail
. "$(dirname "$(dirname "$(readlink -f "$0")")")/env.sh"
mkdir -p "$O/feats"
exec > >(tee -a "$O/feats/parity.log") 2>&1
cd "$CODE/capva"
[ -f "$O/feats/frozen_captions.pt" ] || python export_feats.py --frozen-captions "$O/feats/frozen_captions.pt"
for s in 24 0 42; do
  [ -f "$O/feats/seed$s.pt" ] || python export_feats.py --ckpt "$R/fast/outputs/fast_seed$s/model_best.pth" --out "$O/feats/seed$s.pt"
done
python baseline.py parity
