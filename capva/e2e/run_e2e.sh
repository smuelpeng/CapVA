#!/usr/bin/env bash
# End-to-end CapVA video branch. usage: run_e2e.sh TAG [MODS] [EXTRA ARGS...]
#   TAG   output dir under $CAPVA_RUNS/capva-opt/e2e/ (and job label)
#   MODS  comma list of him,mga,pcl; empty = plain X-Pool through this code
#   EXTRA forwarded to train_e2e.py, e.g. --split 9k --seed 0
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
tag=${1:?tag}; mods=${2:-}; shift 2 2>/dev/null || shift $#
mkdir -p "$O/e2e/$tag"
REF=""; [ "${CHECK_REF:-1}" = 1 ] && REF="--check-ref $O/backbone/outputs/dev8k_seed24/model_best.pth"
python "$CODE/capva/e2e/train_e2e.py" --mods "$mods" --out "$O/e2e/$tag" $REF "$@" ${EXTRA:-} 2>&1 \
  | grep --line-buffered -v "Loading weights" | tee -a "$O/e2e/$tag/run.log"
