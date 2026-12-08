#!/usr/bin/env bash
# 1K-A scoring of the e2e checkpoints, report-only.
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
mkdir -p "$O/e2e/evaltest"
python "$CODE/capva/e2e/eval_test.py" --workers "${WORKERS:-16}" 2>&1 \
  | grep --line-buffered -v "Loading weights" | tee -a "$O/e2e/evaltest/run.log"
