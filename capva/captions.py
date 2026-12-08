"""The 34-text caption set per video behind the 51.07 baseline, in a fixed slot order.

slots 0-10   paper structured fields, whole video (PAPER_FIELDS order; slot 10 = overall_summary)
slots 11-13  paper segment summaries (3 segments, in time order)
slots 14-17  Qwen2.5-VL-7B short retrieval-style captions
slots 18-21  Qwen3-VL-8B short temporal captions
slots 22-33  Qwen3-VL-30B v2 short captions (12; video3920 falls back to 8 old English ones)
Videos with fewer texts are padded by cycling their own list, as in
xpool-repro/capbranch/train_cap_branch.py (build_caps), so the order and K match the
runs already reported.
"""
import gzip, json
from common import PAPER_FIELDS, PAPER_CAPTIONS, CAPTION_FILES

OVERALL_SLOT = 10
SEGMENT_SLOTS = (11, 12, 13)


def _open(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def load_paper(path=PAPER_CAPTIONS, fields=PAPER_FIELDS.split(",")):
    out = {}
    for line in _open(path):
        r = json.loads(line)
        o = r["overall"]; base = (o.get("overall_summary") or "").strip()
        assert base, r["video_id"]
        t = [(o.get(f) or "").strip() or base for f in fields]
        t += [(s["fields"].get("summary") or "").strip() or base for s in r["segments"]]
        assert len(t) == len(fields) + 3
        out[r["video_id"]] = t
    return out


def load_list(path):
    out = {}
    for line in _open(path):
        r = json.loads(line)
        out[r["video_id"]] = [c.strip() for c in r["captions"] if c and c.strip()]
    return out


def load_captions():
    """{video_id: [34 texts]} and K."""
    srcs = [load_paper()] + [load_list(p) for p in CAPTION_FILES]
    vids = set(srcs[0])
    for s in srcs[1:]:
        vids &= set(s)
    assert len(vids) == 10000, len(vids)
    caps = {v: [c for s in srcs for c in s[v]] for v in vids}
    k = max(len(t) for t in caps.values())
    for v, t in caps.items():
        assert t, v
        if len(t) < k:
            caps[v] = (t * k)[:k]
    assert k == 34, k
    return caps, k
