"""Score the end-to-end checkpoints on 1K-A (test), report-only.

No training, no selection. Used once, after the module set was fixed on dev, to see where the
dev gains land on the published test split. Same 8K backbone, same caption branch text set, same
z-score fusion at 0.27 as the 51.07 baseline.

Rows evaluated, all on the same 1,000 JSFUSION queries:
  xpool8k   dev8k X-Pool checkpoint (official trainer, 8K split)  -- reference for the script
  pcl, mga, him, all   e2e/<tag>/model_best.pt
Fusion uses capbranch/src_all11_qwen8_new30b/caption_sims_1ka.pt (the caption branch of 51.07).
usage: python eval_test.py [--workers 16] [--out eval_test.json]
"""
import argparse, json, os, sys
import torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here)); sys.path.insert(0, here)
from common import REPRO, OPT, msrvtt, CLIP_SNAPSHOT
from captions import load_paper
from capva_model import CapVAVideo
from baseline import fuse, metrics
from train_e2e import encode_videos, encode_queries, score_matrix

dev = torch.device("cuda")
CAP_1KA = os.path.join(REPRO, "capbranch", "src_all11_qwen8_new30b", "caption_sims_1ka.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(OPT, "e2e", "eval_test.json"))
    a = ap.parse_args()
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(CLIP_SNAPSHOT)
    paper = load_paper()
    caps = {v: [t[10], t[11], t[12], t[13]] for v, t in paper.items()}

    _, _, test = msrvtt()
    vids = [r["video_id"] for r in test]
    queries = [r["sentence"] for r in test]
    assert len(vids) == 1000
    gt = torch.arange(len(vids))
    ref = torch.load(CAP_1KA, map_location="cpu")
    assert ref["ids"] == vids, "caption sims and test rows must be in the same order"
    cap = ref["sims"].float()

    MODS = {"pcl": ("pcl",), "mga": ("mga",), "him": ("him",), "all": ("him", "mga", "pcl")}
    models = [("xpool8k", (), os.path.join(OPT, "backbone", "outputs", "dev8k_seed24", "model_best.pth"))]
    for tag, mods in MODS.items():
        p = os.path.join(OPT, "e2e", tag, "model_best.pt")
        if os.path.exists(p):
            models.append((tag, mods, p))

    rows = []
    for tag, mods, path in models:
        m = CapVAVideo(mods).to(dev)
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        miss, unexp = m.load_state_dict(sd, strict=False)
        assert not unexp and all("position_ids" in k for k in miss), (miss, unexp)
        m.eval()
        fr = encode_videos(m, vids, caps, tok, a.workers)
        q, w, mask = encode_queries(m, queries, tok)
        s = score_matrix(m, q, w, mask, fr)
        r = dict(tag=tag, video=metrics(s), fused=metrics(fuse(s, cap)))
        torch.save(s, os.path.join(OPT, "e2e", f"test_video_sims_{tag}.pt"))
        rows.append(r); print(json.dumps(r), flush=True)
        del m, fr; torch.cuda.empty_cache()

    json.dump(dict(rows=rows, caption_only=metrics(cap)), open(a.out, "w"), indent=1)
    print(json.dumps(dict(caption_only=metrics(cap)["R1"])), flush=True)


if __name__ == "__main__":
    main()
