"""Train CapVA modules on top of a frozen backbone (exported features) and select on dev.

Modes
  capbase   caption-branch baseline: X-Pool attention pool over the 34 frozen-CLIP caption
            embeddings, identity init, lr 3e-5, wd 0.2, bs 32, logit scale 100 (same recipe as
            xpool-repro/capbranch/train_cap_branch.py). Epoch picked on dev caption R@1.
  video     video branch = backbone X-Pool pool (loaded from the checkpoint) + --mods subset of
            {him, mga, pcl}; every module starts as an exact no-op.
  caption   caption branch = capbase pool + qchm (gated, g = 0 at init).

For video/caption the dev metric is the FUSED T2V R@1 (other branch held at baseline, z-score
fusion at 0.27) on all 20 queries of each of the 1,000 dev videos, and epoch 0 (= baseline,
before any update) is always a candidate. A module is kept only if some epoch beats epoch 0.

--full trains on all 9K training videos for exactly --epochs epochs and writes the 1K-A score
matrix instead of selecting (for the final three-seed evaluation).
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from common import msrvtt, dev_split
from captions import OVERALL_SLOT, SEGMENT_SLOTS
from baseline import xpool, fuse, metrics, W_CAP
import capva_modules as M

dev = torch.device(os.environ.get("HEADS_DEVICE", "cuda"))


def setup(a):
    train_ids, train_sents, test = msrvtt()
    D = torch.load(a.frozen, map_location="cpu", mmap=True)
    vids = D["vids"]; vidx = {v: i for i, v in enumerate(vids)}
    q_vid = torch.tensor([vidx[v] for v, _ in train_sents])
    devset = set(dev_split(train_ids))
    is_dev = torch.tensor([v in devset for v, _ in train_sents])
    pairs = torch.stack([torch.arange(len(train_sents)), q_vid], 1)
    tr_pairs = pairs if a.full else pairs[~is_dev]
    dev_q = torch.nonzero(is_dev).squeeze(1)
    dev_vids = torch.tensor(sorted({int(q_vid[i]) for i in dev_q.tolist()}))
    pos = {int(v): j for j, v in enumerate(dev_vids)}
    dev_gt = torch.tensor([pos[int(q_vid[i])] for i in dev_q.tolist()])
    test_q = torch.arange(len(train_sents), len(train_sents) + len(test))
    test_v = torch.tensor([vidx[r["video_id"]] for r in test])
    ev = dict(q=test_q, v=test_v, gt=torch.arange(len(test))) if a.full else dict(q=dev_q, v=dev_vids, gt=dev_gt)
    if a.smoke:  # CPU check of shapes: 100 dev videos, their queries, 20 steps per epoch
        keep = ev["gt"] < 100
        ev = dict(q=ev["q"][keep][:300], v=ev["v"][:100], gt=ev["gt"][keep][:300])
    return D, tr_pairs, ev, [r["video_id"] for r in test]


def sched_opt(params, a, steps):
    opt = torch.optim.AdamW(params, weight_decay=a.wd)
    warm = int(0.1 * steps)
    f = lambda s: s / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


def qmask(lens, L=32):
    return torch.arange(L, device=lens.device)[None] < lens[:, None]


# ---------------------------------------------------------------- caption branch
class CapHead(torch.nn.Module):
    def __init__(self, pool_state, qchm):
        super().__init__()
        self.pool = xpool(pool_state)
        self.qchm = M.QCHM() if qchm else None

    def sims(self, qs, qt, qm, cs, kv):
        c = self.pool(qs, cs).transpose(0, 1)          # (Bq, V, d)
        if self.qchm is not None:
            c = c + self.qchm(qt, qm, kv)
        return F.cosine_similarity(qs[:, None], c, dim=-1)


def cap_tokens(D, v):
    t = D["ctok"][v].to(dev, non_blocking=True)        # (V, K, 32, d)
    m = qmask(D["clen"][v].to(dev).flatten()).view(len(v), -1)
    return t.view(len(v), -1, t.shape[-1]), m


@torch.no_grad()
def cap_scores(h, D, q, v, qc=64, vc=25):
    h.eval()
    out = torch.empty(len(q), len(v))
    for j in range(0, len(v), vc):
        vv = v[j:j + vc]; cs = D["csent"][vv].to(dev).float()
        kv = h.qchm.kv(*cap_tokens(D, vv)) if h.qchm is not None else None
        for i in range(0, len(q), qc if kv is not None else 4096):
            qq = q[i:i + (qc if kv is not None else 4096)]
            qs = D["qsent"][qq].to(dev).float()
            qt = D["qtok"][qq].to(dev) if kv is not None else None
            qm = qmask(D["qlen"][qq].to(dev)) if kv is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=kv is not None):
                out[i:i + len(qq), j:j + len(vv)] = h.sims(qs, qt, qm, cs, kv).float().cpu()
    return out


# ---------------------------------------------------------------- video branch
class VideoHead(torch.nn.Module):
    def __init__(self, pool_state, mods, mga_agg):
        super().__init__()
        self.pool = xpool(pool_state)
        self.him = M.HIM(SEGMENT_SLOTS, [OVERALL_SLOT]) if "him" in mods else None
        self.mga = M.MGA(agg=mga_agg) if "mga" in mods else None
        self.pcl = M.PCLQCross() if "pcl" in mods else None

    def frames(self, fr, caps):
        return self.him(fr, caps) if self.him is not None else fr.float()

    def sims(self, qs, qt, qm, fr, with_pooled=False):
        p = self.pool(qs, fr)                           # (V, Bq, d)
        s = F.cosine_similarity(qs[None], p, dim=-1).t()
        cos = s
        if self.mga is not None:
            s = s + self.mga(qt, qm, fr)
        return (s, cos, p) if with_pooled else s


@torch.no_grad()
def video_scores(h, V, q, v, qc=2000, vc=50):
    h.eval()
    fr = torch.cat([h.frames(V["frames"][v[j:j + 200]].to(dev), V["csent"][v[j:j + 200]].to(dev))
                    for j in range(0, len(v), 200)])
    out = torch.empty(len(q), len(v))
    for i in range(0, len(q), qc):
        qq = q[i:i + qc]
        qs = V["qsent"][qq].to(dev).float(); qt = V["qtok"][qq].to(dev); qm = qmask(V["qlen"][qq].to(dev))
        for j in range(0, len(v), vc):
            out[i:i + len(qq), j:j + vc] = h.sims(qs, qt, qm, fr[j:j + vc]).float().cpu()
    return out


# ---------------------------------------------------------------- training loop
def run(a):
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    D, pairs, ev, test_ids = setup(a)
    from modules.loss import CLIPLoss  # X-Pool's (sys.path set by baseline.py)
    loss_fn = CLIPLoss()
    # frozen-CLIP tensors are memory-mapped; copy what this mode reads into GPU memory once
    # (caption tokens are ~11 GB fp16, query tokens ~6 GB), so batches are not random disk reads
    if a.mode in ("capbase", "caption"):
        for k in ("csent", "qsent") + (("ctok", "clen", "qtok", "qlen") if a.mode == "caption" else ()):
            D[k] = D[k].to(dev)
    if a.mode == "capbase":
        h = CapHead(None, False)
        scale = math.log(100.0); new = []
    elif a.mode == "caption":
        h = CapHead(torch.load(a.cap_pool), "qchm" in a.mods)
        scale = math.log(100.0); new = list(h.qchm.parameters()) if h.qchm is not None else []
    else:
        V = torch.load(a.feats, map_location="cpu")
        assert V["vids"] == D["vids"]
        # the checkpoint stores CLIP's logit_scale parameter, which is already log(scale)
        h = VideoHead(V["pool"], a.mods, a.mga_agg); scale = V["logit_scale"]
        new = [p for n, p in h.named_parameters() if not n.startswith("pool.")]
        for k in ("frames", "csent", "qsent", "qtok", "qlen"):
            V[k] = V[k].to(dev)
    h = h.to(dev)
    groups = [{"params": list(h.pool.parameters()), "lr": a.pool_lr}]
    if new:
        groups.append({"params": new, "lr": a.lr})
    spe = 20 if a.smoke else math.ceil(len(pairs) / a.bs)
    opt, sch = sched_opt(groups, a, spe * a.epochs)
    sc_t = torch.tensor(scale, device=dev)

    # the other branch at baseline, for fused dev selection
    other = None
    if not a.full and a.mode == "video":
        other = torch.load(os.path.join(a.cap_dir, "dev_caption_sims.pt"))
    if not a.full and a.mode == "caption":  # baseline video branch scores on the same dev queries/videos
        Vb = torch.load(a.feats, map_location="cpu", mmap=True)
        Vb = {k: Vb[k] for k in ("frames", "csent", "qsent", "qtok", "qlen")} | {"pool": Vb["pool"]}
        other = video_scores(VideoHead(Vb["pool"], [], a.mga_agg).to(dev), Vb, ev["q"], ev["v"])  # CPU indices into CPU tensors
        del Vb

    def score():
        if a.mode == "video":
            return video_scores(h, V, ev["q"], ev["v"])
        return cap_scores(h, D, ev["q"], ev["v"])

    def evaluate(ep):
        s = score(); r = dict(epoch=ep, own=metrics(s, ev["gt"]))
        if other is not None:
            # fuse(video, caption): s is the video branch in video mode, the caption branch otherwise
            r["fused"] = metrics(fuse(s, other) if a.mode == "video" else fuse(other, s), ev["gt"])
        for mod in ("mga", "qchm"):
            m = getattr(h, mod, None)
            if m is not None:
                r[f"{mod}_g"] = round(m.g.item(), 4)
        return r, s

    hist, states, best = [], [], None
    if not a.full and a.mode != "capbase":
        r, _ = evaluate(0); hist.append(r); print(json.dumps(r), flush=True)
        states.append({k: x.detach().cpu().clone() for k, x in h.state_dict().items()})
    for ep in range(1, a.epochs + 1):
        h.train(); perm = torch.randperm(len(pairs)); tl = 0.0; te = time.time()
        for s in range(spe):
            idx = pairs[perm[s * a.bs:(s + 1) * a.bs]]
            qi, vi = idx[:, 0], idx[:, 1]
            if a.mode == "video":
                qi_d, vi_d = qi.to(dev), vi.to(dev)
                qs = V["qsent"][qi_d].float(); qt = V["qtok"][qi_d]; qm = qmask(V["qlen"][qi_d])
                caps = V["csent"][vi_d]
                fr = h.frames(V["frames"][vi_d], caps)
                sims, cos, p = h.sims(qs, qt, qm, fr, with_pooled=True)
                loss = loss_fn(sims, sc_t)
                if h.pcl is not None:
                    r = h.pcl(qs, caps[:, [OVERALL_SLOT, *SEGMENT_SLOTS]])
                    c = caps[:, OVERALL_SLOT].float()
                    qc = F.normalize(qs, dim=-1) @ F.normalize(c, dim=-1).t()
                    vpos = p[torch.arange(len(qi)), torch.arange(len(qi))]
                    loss = loss + a.pcl_lambda * M.pcl_loss(cos, r, vpos, qc, c, a.pcl_rho, sc_t.exp())
            else:
                qs = D["qsent"][qi].to(dev).float(); cs = D["csent"][vi].to(dev).float()
                kv = qt = qm = None
                if a.mode == "caption" and h.qchm is not None:
                    qt = D["qtok"][qi].to(dev); qm = qmask(D["qlen"][qi].to(dev))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.mode == "caption"):
                    if qt is not None:
                        kv = h.qchm.kv(*cap_tokens(D, vi))
                    sims = h.sims(qs, qt, qm, cs, kv)
                loss = loss_fn(sims.float(), sc_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True); tl += loss.item()
        if a.full:
            print(json.dumps(dict(epoch=ep, train_loss=round(tl / spe, 4), epoch_s=round(time.time() - te, 1))), flush=True)
            continue
        r, s = evaluate(ep); r.update(train_loss=round(tl / spe, 4), epoch_s=round(time.time() - te, 1))
        hist.append(r); print(json.dumps(r), flush=True)
        states.append({k: x.detach().cpu().clone() for k, x in h.state_dict().items()})

    if a.full:
        s = score()
        torch.save(dict(ids=test_ids, sims=s), os.path.join(a.out, "sims_1ka.pt"))
        torch.save(h.state_dict(), os.path.join(a.out, "head.pt"))
        out = dict(args=vars(a), test_own=metrics(s), seconds=round(time.time() - t0, 1))
    else:
        key = (lambda r: r["own"]["R1"]) if a.mode == "capbase" else (lambda r: r["fused"]["R1"])
        best = max(hist, key=key)
        h.load_state_dict(states[hist.index(best)])
        if a.mode == "capbase":
            torch.save(h.pool.state_dict(), os.path.join(a.out, "cap_pool.pt"))
            torch.save(score(), os.path.join(a.out, "dev_caption_sims.pt"))
        torch.save(h.state_dict(), os.path.join(a.out, "head.pt"))
        out = dict(args=vars(a), history=hist, selected_epoch=best["epoch"],
                   gain_over_epoch0=None if a.mode == "capbase" else round(key(best) - key(hist[0]), 2),
                   seconds=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k not in ("args", "history")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["capbase", "video", "caption"], required=True)
    ap.add_argument("--mods", default="", help="comma list: him,mga,pcl (video) or qchm (caption)")
    ap.add_argument("--feats", help="export_feats.py output of the backbone (video mode; caption mode for dev fusion)")
    ap.add_argument("--frozen", required=True, help="frozen_captions.pt")
    ap.add_argument("--cap-pool", help="capbase cap_pool.pt (caption mode)")
    ap.add_argument("--cap-dir", help="capbase output dir with dev_caption_sims.pt (video mode, dev fusion)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--pool-lr", type=float, default=3e-5); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.2); ap.add_argument("--seed", type=int, default=24)
    ap.add_argument("--mga-agg", choices=["mean", "max"], default="mean")
    ap.add_argument("--pcl-lambda", type=float, default=0.5); ap.add_argument("--pcl-rho", type=float, default=0.1)
    a = ap.parse_args()
    a.mods = [m for m in a.mods.split(",") if m]
    run(a)


if __name__ == "__main__":
    main()
