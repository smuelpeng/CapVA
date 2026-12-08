"""Shared definitions: paths, the dev split, the caption set.

Paths resolve relative to this repository and can be overridden by environment variables:
  CAPVA_XPOOL     clone of X-Pool (github.com/layer6ai-labs/xpool, commit bc88718).
                  Default: <repo>/third_party/xpool. Its data/MSRVTT/*.csv|json are the
                  9K split and the 1K-A test rows, and its modules/ are imported directly.
  CAPVA_RUNS      where runs write checkpoints, features and score matrices.
                  Default: <repo>/runs
  CAPVA_CAPTIONS  the caption files. Default: <repo>/captions
  FRAME_CACHE     uint8 frame cache from xpool_repro/fast/build_frame_cache.py.
                  Default: <CAPVA_RUNS>/frame_cache_u12
  CLIP_SNAPSHOT   OpenAI CLIP ViT-B/32 weights, a local snapshot directory or a hub id.
                  Default: openai/clip-vit-base-patch32

The dev split is the one every caption-branch run has used: the 1,000 of the 9K training
videos that come first in SHA-256 order of their id. Module selection happens on it, so the
backbone used for selection must be trained on the other 8,000 videos only.
"""
import csv, hashlib, json, os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XPOOL = os.environ.get("CAPVA_XPOOL", f"{CODE}/third_party/xpool")
RUNS = os.environ.get("CAPVA_RUNS", f"{CODE}/runs")
OPT = f"{RUNS}/capva-opt"          # outputs of this codebase (features, heads, e2e)
REPRO = f"{RUNS}/xpool-repro"      # outputs of the X-Pool reproduction and caption branch
CAPS = os.environ.get("CAPVA_CAPTIONS", f"{CODE}/captions")
CLIP_SNAPSHOT = os.environ.get("CLIP_SNAPSHOT", "openai/clip-vit-base-patch32")
FRAME_CACHE = os.environ.get("FRAME_CACHE", f"{RUNS}/frame_cache_u12")

# the 34-text caption set behind the 51.07 three-seed mean
PAPER_FIELDS = ("scene_summary,characters_summary,objects_summary,event_summary,actions_summary,"
                "text_summary,emotions_summary,sensory_audio_summary,presentation_style_summary,"
                "narrative_summary,overall_summary")
CAPTION_FILES = (f"{CAPS}/msrvtt.qwen25.search.jsonl.gz",       # 4 short retrieval-style (Qwen2.5-VL-7B)
                 f"{CAPS}/msrvtt.qwen3.temporal.jsonl.gz",      # 4 short temporal (Qwen3-VL-8B)
                 f"{CAPS}/msrvtt.qwen3-30b.v2.jsonl.gz")        # 12 short v2 (Qwen3-VL-30B-A3B)
PAPER_CAPTIONS = f"{CAPS}/msrvtt.paper.s3.jsonl.gz"             # 11 structured fields + 3 segments


def msrvtt(xpool=XPOOL):
    """train video ids (9K), train (video, query) sentence pairs, 1K-A test rows."""
    d = os.path.join(xpool, "data", "MSRVTT")
    train_ids = sorted(set(r["video_id"] for r in csv.DictReader(open(os.path.join(d, "MSRVTT_train.9k.csv")))))
    test = list(csv.DictReader(open(os.path.join(d, "MSRVTT_JSFUSION_test.csv"))))
    sents = [(s["video_id"], s["caption"]) for s in json.load(open(os.path.join(d, "MSRVTT_data.json")))["sentences"]]
    tr = set(train_ids)
    train_sents = [(v, c) for v, c in sents if v in tr]
    assert len(train_ids) == 9000 and len(train_sents) == 180000 and len(test) == 1000
    return train_ids, train_sents, test


def dev_split(train_ids, n=1000):
    """the n training videos first in SHA-256 order of their id (held out for selection)."""
    return sorted(train_ids, key=lambda v: hashlib.sha256(v.encode()).hexdigest())[:n]
