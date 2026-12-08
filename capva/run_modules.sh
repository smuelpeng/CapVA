#!/usr/bin/env bash
# Module selection on the 8K backbone (dev split never seen in training).
# Each run: epoch 0 = baseline, 3 epochs, selection on fused dev R@1. ctrl = same training, no module.
set -euo pipefail
. "$(dirname "$(dirname "$(readlink -f "$0")")")/env.sh"
cd "$CODE/capva"
[ -f "$O/feats/dev8k.pt" ] || python export_feats.py --ckpt "$O/backbone/outputs/dev8k_seed24/model_best.pth" \
  --out "$O/feats/dev8k.pt" 2>&1 | grep -v "Loading weights"
F="--frozen $O/feats/frozen_captions.pt --feats $O/feats/dev8k.pt --epochs 3"
run() { name=$1; shift; mkdir -p "$O/heads/$name"; [ -f "$O/heads/$name/summary.json" ] && return 0
  echo "=== $name"; python train_heads.py $F --out "$O/heads/$name" "$@" 2>&1 | tee "$O/heads/$name/run.log"; }
run v_ctrl     --mode video   --cap-dir "$O/heads/capbase"
run v_him      --mode video   --cap-dir "$O/heads/capbase" --mods him
run v_mga_mean --mode video   --cap-dir "$O/heads/capbase" --mods mga --mga-agg mean
run v_mga_max  --mode video   --cap-dir "$O/heads/capbase" --mods mga --mga-agg max
run v_pcl      --mode video   --cap-dir "$O/heads/capbase" --mods pcl --pcl-lambda 0.5 --pcl-rho 0.1
run c_ctrl     --mode caption --cap-pool "$O/heads/capbase/cap_pool.pt"
run c_qchm     --mode caption --cap-pool "$O/heads/capbase/cap_pool.pt" --mods qchm
HEADS=$O/heads python - <<'PY'
import json, os
H = os.environ["HEADS"]
print(f"{'run':<12}{'ep0 fused':>10}{'best fused':>11}{'sel ep':>7}{'gain':>7}")
for n in ["v_ctrl","v_him","v_mga_mean","v_mga_max","v_pcl","c_ctrl","c_qchm"]:
    p=f"{H}/{n}/summary.json"
    if not os.path.exists(p): continue
    s=json.load(open(p)); h=s["history"]; b=[r for r in h if r["epoch"]==s["selected_epoch"]][0]
    print(f"{n:<12}{h[0]['fused']['R1']:>10.2f}{b['fused']['R1']:>11.2f}{s['selected_epoch']:>7}{s['gain_over_epoch0']:>7.2f}")
PY
