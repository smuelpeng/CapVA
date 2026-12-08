#!/usr/bin/env bash
# After full generation: redo videos whose output is unusable (fewer than 6 captions, or any
# Chinese text), merge, then run the caption-branch evaluation (capbranch/run_new30b.sh).
set -euo pipefail
. "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")/env.sh"
Q30=${Q30:-Qwen/Qwen3-VL-30B-A3B-Instruct}
G=$R/capgen
cd "$G"
M=full/msrvtt.qwen3-30b.v2.jsonl
[ -f full/msrvtt.qwen3-30b.v2.orig.jsonl ] || cp "$M" full/msrvtt.qwen3-30b.v2.orig.jsonl
python - <<'PY'
import json, re
cjk = re.compile(r"[一-鿿]")
rows = [json.loads(l) for l in open("full/msrvtt.qwen3-30b.v2.orig.jsonl")]
assert len(rows) == 10000
bad = [r["video_id"] for r in rows if len(r["captions"]) < 6 or any(cjk.search(c) for c in r["captions"])]
json.dump(bad, open("full/repair_ids.json", "w"))
print(json.dumps(dict(repair_videos=len(bad))))
PY
if [ "$(python -c "import json;print(len(json.load(open('full/repair_ids.json'))))")" -gt 0 ]; then
  python "$CODE/xpool_repro/capgen/gen_caps.py" --videos "$VIDEOS" --video-list full/repair_ids.json \
    --model "$Q30" --out full/repair.jsonl --n 12 --prompt v2 --rep-penalty 1.05 --batch 4 --english 2>&1 | grep -v "Loading weights"
fi
python - <<'PY'
import json, re, os
C = os.environ["CAPVA_CAPTIONS"] + "/"
cjk = re.compile(r"[一-鿿]")
rows = {r["video_id"]: r for r in map(json.loads, open("full/msrvtt.qwen3-30b.v2.orig.jsonl"))}
fixed = still_bad = 0
if os.path.exists("full/repair.jsonl"):
    for r in map(json.loads, open("full/repair.jsonl")):
        caps = [c for c in r["captions"] if not cjk.search(c)]
        if len(caps) >= len([c for c in rows[r["video_id"]]["captions"] if not cjk.search(c)]):
            r["captions"] = caps; r["repaired"] = True; rows[r["video_id"]] = r; fixed += 1
for r in rows.values():  # drop any Chinese caption left anywhere
    r["captions"] = [c for c in r["captions"] if not cjk.search(c)]
    still_bad += len(r["captions"]) < 6
# a clip whose replies stay Chinese even when asked for English (video3920: a BBC wildlife
# clip with Chinese subtitles) falls back to the existing English Qwen captions
import gzip
empty = [v for v, r in rows.items() if not r["captions"]]
if empty:
    old = {}
    for f in ("msrvtt.qwen25.search.jsonl.gz", "msrvtt.qwen3.temporal.jsonl.gz"):
        for r in map(json.loads, gzip.open(C + f, "rt")):
            if r["video_id"] in empty:
                old.setdefault(r["video_id"], []).extend(c for c in r["captions"] if c.strip() and not cjk.search(c))
    for v in empty:
        rows[v]["captions"] = old.get(v, []); rows[v]["fallback"] = "qwen_old"
    print(json.dumps(dict(fallback={v: len(rows[v]["captions"]) for v in empty})))
    empty = [v for v, r in rows.items() if not r["captions"]]
with open("full/msrvtt.qwen3-30b.v2.jsonl", "w") as f:
    for v in sorted(rows, key=lambda v: int(v[5:])):
        f.write(json.dumps(rows[v], ensure_ascii=False) + "\n")
print(json.dumps(dict(merged=len(rows), repaired=fixed, under_6_after=still_bad, empty_after=empty)))
assert not empty, "videos with no captions left; build_caps would fail"
PY
# repo copy of the output: gzip -9 -c full/msrvtt.qwen3-30b.v2.jsonl > "$CAPS/msrvtt.qwen3-30b.v2.jsonl.gz"
bash "$CODE/xpool_repro/capbranch/run_new30b.sh"
