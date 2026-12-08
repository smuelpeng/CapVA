"""Strong baseline: X-Pool video branch + frozen-CLIP caption branch (34 texts) + z-score fusion.

Scoring, all on exported features (export_feats.py):
  S_QV(q, v) = cos(q, XPool(q, frames_v))                 video branch, fine-tuned CLIP
  S_QC(q, v) = cos(q', XPool_c(q', captions_v))           caption branch, frozen CLIP (q' = frozen query emb)
  S(q, v)    = 0.73 z(S_QV) + 0.27 z(S_QC)                z = per-query standardization over candidates
The 0.27 weight is Cap4Video's, fixed before looking at any test number.

`python baseline.py parity` rebuilds the 51.07 three-seed result from features and checks it
against the score matrices saved by the original runs (fusion/video_sims_final_seed*.pt,
capbranch/src_all11_qwen8_new30b/caption_sims_1ka.pt).
"""
import json, os, sys, types
import torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from common import XPOOL, REPRO, OPT, msrvtt

sys.path.insert(0, XPOOL)
from modules.transformer import Transformer

W_CAP = 0.27
SEEDS = (24, 0, 42)


def xpool(state=None, dropout=0.3):
    p = Transformer(types.SimpleNamespace(embed_dim=512, num_mha_heads=1, transformer_dropout=dropout))
    if state is not None:
        p.load_state_dict(state)
    return p


@torch.no_grad()
def pooled_sims(pool, q, items, chunk=100):
    """sims[t, v] = cos(q_t, pool(q_t, items_v)); items (V, K, d)."""
    qn = torch.nn.functional.normalize(q, dim=-1)
    s = torch.empty(q.shape[0], items.shape[0], device=q.device)
    for i in range(0, items.shape[0], chunk):
        p = torch.nn.functional.normalize(pool(q, items[i:i + chunk]), dim=-1)
        s[:, i:i + chunk] = torch.einsum("td,vtd->tv", qn, p)
    return s


def z(s):
    return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True)


def fuse(sv, sc, w=W_CAP):
    return (1 - w) * z(sv) + w * z(sc)


def metrics(s, gt=None):
    """T2V R@1/5/10 (and MdR) of a (queries x videos) matrix; gt defaults to the diagonal."""
    gt = torch.arange(s.shape[0], device=s.device) if gt is None else gt
    r = (s > s.gather(1, gt[:, None])).sum(1).float()
    return dict(R1=100 * (r == 0).float().mean().item(), R5=100 * (r < 5).float().mean().item(),
                R10=100 * (r < 10).float().mean().item(), MdR=r.median().item() + 1)


def test_index(feats):
    _, train_sents, test = msrvtt()
    vidx = {v: i for i, v in enumerate(feats["vids"])}
    q = torch.arange(len(train_sents), len(train_sents) + len(test))
    v = torch.tensor([vidx[r["video_id"]] for r in test])
    return q, v, [r["video_id"] for r in test]


def parity():
    dev = torch.device("cuda")
    fc = torch.load(f"{OPT}/feats/frozen_captions.pt", map_location="cpu")
    q, v, ids = test_index(fc)
    cap_pool = xpool(torch.load(f"{REPRO}/capbranch/src_all11_qwen8_new30b/cap_pool.pt")).to(dev).eval()
    sc = pooled_sims(cap_pool, fc["qsent"][q].to(dev), fc["csent"][v].float().to(dev))
    ref_c = torch.load(f"{REPRO}/capbranch/src_all11_qwen8_new30b/caption_sims_1ka.pt")
    assert ref_c["ids"] == ids
    out = dict(caption=dict(R1=metrics(sc)["R1"], R1_ref=metrics(ref_c["sims"].to(dev))["R1"],
                            max_abs_diff=(sc.cpu() - ref_c["sims"]).abs().max().item()))
    rows = []
    for s in SEEDS:
        f = torch.load(f"{OPT}/feats/seed{s}.pt", map_location="cpu")
        assert f["vids"] == fc["vids"]
        pool = xpool(f["pool"]).to(dev).eval()
        sv = pooled_sims(pool, f["qsent"][q].to(dev), f["frames"][v].float().to(dev))
        ref_v = torch.load(f"{REPRO}/fusion/video_sims_final_seed{s}.pt")
        assert ref_v["ids"] == ids
        r = dict(seed=s, video_R1=metrics(sv)["R1"], video_R1_ref=metrics(ref_v["sims"].to(dev))["R1"],
                 video_max_abs_diff=(sv.cpu() - ref_v["sims"]).abs().max().item(),
                 fused=metrics(fuse(sv, sc)), fused_ref_R1=metrics(fuse(ref_v["sims"].to(dev), ref_c["sims"].to(dev)))["R1"])
        rows.append(r); print(json.dumps(r), flush=True)
    out["seeds"] = rows
    out["mean_fused_R1"] = sum(r["fused"]["R1"] for r in rows) / len(rows)
    out["mean_fused_R1_ref"] = sum(r["fused_ref_R1"] for r in rows) / len(rows)
    json.dump(out, open(f"{OPT}/feats/parity.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("caption", "mean_fused_R1", "mean_fused_R1_ref")}), flush=True)


if __name__ == "__main__":
    {"parity": parity}[sys.argv[1]]()
