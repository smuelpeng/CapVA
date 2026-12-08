#!/usr/bin/env bash
# Full MSR-VTT (10,000 videos) short captions: Qwen3-VL-30B-A3B-Instruct, prompt v2, frames only.
# 4 GPUs, one process per GPU, every 4th video each. Resumable per shard.
# Set Q30 to a local model directory, or leave it as the hub id.
set -uo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
Q30=${Q30:-Qwen/Qwen3-VL-30B-A3B-Instruct}
G=$R/capgen; mkdir -p "$G/full"; cd "$G"
python - <<'PY'
import json, os
vids = sorted((f.rsplit(".", 1)[0] for f in os.listdir(os.environ["VIDEOS"]) if f.startswith("video")), key=lambda v: int(v[5:]))
assert len(vids) == 10000, len(vids)
for i in range(4):
    json.dump(vids[i::4], open(f"full_shard{i}.json", "w"))
PY
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python "$CODE/xpool_repro/capgen/gen_caps.py" --videos "$VIDEOS" \
    --video-list full_shard$i.json --model "$Q30" --out full/v2-30b.shard$i.jsonl \
    --n 12 --prompt v2 --rep-penalty 1.05 --batch 4 2>&1 | grep --line-buffered -v "Loading weights" > full/shard$i.log &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
cat full/v2-30b.shard{0,1,2,3}.jsonl | python -c "
import json,sys
rows={}
for l in sys.stdin:
    r=json.loads(l); rows[r['video_id']]=r
assert len(rows)==10000, len(rows)
with open('full/msrvtt.qwen3-30b.v2.jsonl','w') as f:
    for v in sorted(rows,key=lambda v:int(v[5:])): f.write(json.dumps(rows[v],ensure_ascii=False)+'\n')
print('merged',len(rows))"
exit $rc
