"""End-to-end CapVA video branch on the 8K split, model_best chosen on the 1K dev split.

Recipe = upstream X-Pool MSR-VTT 9K command: batch 32, 5 epochs, AdamW wd 0.2, 10% warmup +
cosine, CLIP lr 1e-6, pool lr 3e-5, fp32, 12 uniform frames from the cached frames, 10
evaluations per epoch, model_best = best 5-point window of dev T2V R@1 (one query per dev
video, as backbone/launch_dev8k.py). New modules: lr 1e-4; gates lr 1e-3, no weight decay.

Before training (checks, abort on failure):
  1. no-op check: with the modules switched on, scores at init equal scores with them bypassed.
  2. --check-ref CKPT: the final-eval path applied to the dev8k X-Pool checkpoint (no modules)
     must reproduce the fused dev R@1 of the head experiments (50.46).
After training: model_best scored on all 20 queries of each dev video (20,000 x 1,000), fused
with the caption-branch dev scores (heads/capbase/dev_caption_sims.pt, z-score, 0.27).
1K-A is not touched.
usage: python train_e2e.py --mods him,mga,pcl --out DIR [--check-ref dev8k model_best.pth]
"""
import argparse, json, math, os, random, sys, time
from collections import deque
import numpy as np, torch, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here)); sys.path.insert(0, here)
from common import OPT, REPRO, FRAME_CACHE, CLIP_SNAPSHOT, msrvtt, dev_split
from captions import load_paper
from capva_model import CapVAVideo
from baseline import fuse, metrics
from modules.loss import CLIPLoss                      # upstream X-Pool (XPOOL on sys.path via capva_model)
from modules.optimization import AdamW, get_cosine_schedule_with_warmup
from torchvision import transforms
from PIL import Image

dev = torch.device("cuda")
NORM = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
TF = {"train": transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.5, 1.0)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(brightness=0, saturation=0, hue=0), NORM]),
      "test": transforms.Compose([transforms.Resize(224, interpolation=Image.BICUBIC), transforms.CenterCrop(224), NORM])}


class Pairs(torch.utils.data.Dataset):
    """(video id, query) pairs -> frames (12, 3, 224, 224), query text, 4 caption texts."""
    def __init__(self, pairs, caps, split):
        self.pairs, self.caps, self.tf = pairs, caps, TF[split]
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        v, q = self.pairs[i]
        x = torch.from_numpy(np.load(os.path.join(FRAME_CACHE, v + ".npy"))).permute(0, 3, 1, 2).float() / 255
        return {"video": self.tf(x), "text": q, "caps": self.caps[v], "vid": v}


def collate(tok):
    def f(b):
        return {"video": torch.stack([x["video"] for x in b]),
                # max_length explicit: this CLIP snapshot's tokenizer has no default limit, and the
                # paper summaries exceed CLIP's 77 positions (queries are short, so X-Pool never hit it)
                "text": tok([x["text"] for x in b], return_tensors="pt", padding=True, truncation=True, max_length=77),
                "caps": tok([c for x in b for c in x["caps"]], return_tensors="pt", padding=True, truncation=True, max_length=77),
                "vid": [x["vid"] for x in b]}
    return f


def to_dev(b):
    return {k: ({kk: vv.to(dev, non_blocking=True) for kk, vv in v.items()} if isinstance(v, dict) or hasattr(v, "keys")
                else v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def encode_videos(model, vids, caps, tok, workers, bs=64):
    """per video: video features after HIM (V, F, d), in the given order."""
    dl = torch.utils.data.DataLoader(Pairs([(v, "") for v in vids], caps, "test"), batch_size=bs,
                                     num_workers=workers, collate_fn=collate(tok), pin_memory=True)
    out = []
    for b in dl:
        b = to_dev(b); B = b["video"].shape[0]
        c = model.caption_embs(b["caps"], B) if model.him is not None else None
        out.append(model.video_feats(model.frames(b["video"]), c))
    return torch.cat(out)


@torch.no_grad()
def encode_queries(model, texts, tok, bs=512):
    qs, ws, ms = [], [], []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], return_tensors="pt", padding="max_length", truncation=True, max_length=77)
        t = {k: v.to(dev) for k, v in t.items()}
        q, w, m = model.text(t, tokens=True)
        L = int(m.sum(1).max())
        qs.append(q); ws.append(w[:, :L]); ms.append(m[:, :L])
    L = max(w.shape[1] for w in ws)
    ws = [F.pad(w, (0, 0, 0, L - w.shape[1])) for w in ws]; ms = [F.pad(m, (0, L - m.shape[1])) for m in ms]
    return torch.cat(qs), torch.cat(ws), torch.cat(ms)


@torch.no_grad()
def score_matrix(model, q, w, m, fr, qc=1000, vc=100):
    s = torch.empty(len(q), len(fr))
    for i in range(0, len(q), qc):
        for j in range(0, len(fr), vc):
            s[i:i + qc, j:j + vc] = model.scores(q[i:i + qc], w[i:i + qc], m[i:i + qc], fr[j:j + vc])[0].cpu()
    return s


def dev_sets():
    train_ids, train_sents, _ = msrvtt()
    devs = set(dev_split(train_ids))
    order = sorted(devs, key=lambda v: int(v[5:]))           # same order as train_heads.py (numeric id)
    pos = {v: i for i, v in enumerate(order)}
    first = {}
    for v, c in train_sents:
        if v in devs: first.setdefault(v, c)
    sel_q = [first[v] for v in order]                          # model_best selection: 1 query per video
    all_q = [(c, pos[v]) for v, c in train_sents if v in devs]  # final: all 20 queries, train_sents order
    train_pairs = [(v, c) for v, c in train_sents if v not in devs]
    assert len(order) == 1000 and len(all_q) == 20000 and len(train_pairs) == 160000
    return train_pairs, order, sel_q, all_q


def test_sets():
    """--split 9k: train on all 180k pairs, select and report on 1K-A (official X-Pool protocol)."""
    _, train_sents, test = msrvtt()
    order = [r["video_id"] for r in test]
    sel_q = [r["sentence"] for r in test]                      # one query per video, as JSFUSION gives
    return list(train_sents), order, sel_q, [(c, i) for i, c in enumerate(sel_q)]


def final_dev_eval(model, order, all_q, caps, tok, workers):
    model.eval()
    fr = encode_videos(model, order, caps, tok, workers)
    q, w, m = encode_queries(model, [c for c, _ in all_q], tok)
    s = score_matrix(model, q, w, m, fr)
    gt = torch.tensor([p for _, p in all_q])
    cap = torch.load(os.path.join(OPT, "heads", "capbase", "dev_caption_sims.pt"))
    assert cap.shape == s.shape, (cap.shape, s.shape)
    return dict(video=metrics(s, gt), fused=metrics(fuse(s, cap), gt)), s


def final_test_eval(model, order, all_q, caps, tok, workers):
    """report on 1K-A only; caption side is the 51.07 baseline's caption sims (same rows/order)."""
    model.eval()
    fr = encode_videos(model, order, caps, tok, workers)
    q, w, m = encode_queries(model, [c for c, _ in all_q], tok)
    s = score_matrix(model, q, w, m, fr)
    gt = torch.tensor([p for _, p in all_q])
    ref = torch.load(os.path.join(REPRO, "capbranch", "src_all11_qwen8_new30b", "caption_sims_1ka.pt"), map_location="cpu")
    assert ref["ids"] == order, "caption sims and test rows must be in the same order"
    cap = ref["sims"].float()
    assert cap.shape == s.shape, (cap.shape, s.shape)
    return dict(video=metrics(s, gt), fused=metrics(fuse(s, cap), gt)), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mods", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--check-ref", help="dev8k X-Pool model_best.pth: verify the final-eval path first")
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--clip-lr", type=float, default=1e-6); ap.add_argument("--pool-lr", type=float, default=3e-5)
    ap.add_argument("--mod-lr", type=float, default=1e-4); ap.add_argument("--gate-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.2); ap.add_argument("--seed", type=int, default=24)
    ap.add_argument("--him-gate", action="store_true", help="gated HIM residual (starts at exactly no-op)")
    ap.add_argument("--clip-split", action="store_true",
                    help="clip the backbone norm (clip.*, pool_frames.*) separately from the modules, "
                         "so the backbone update matches plain X-Pool regardless of module gradients")
    ap.add_argument("--split", choices=["8k", "9k"], default="8k",
                    help="8k: dev-selected, 160k pairs, model_best on dev (no test use). "
                         "9k: all 180k pairs, model_best on 1K-A window (official X-Pool protocol)")
    ap.add_argument("--pcl-lambda", type=float, default=0.5); ap.add_argument("--pcl-rho", type=float, default=0.1)
    ap.add_argument("--evals-per-epoch", type=int, default=10); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); a.mods = [x for x in a.mods.split(",") if x]
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(CLIP_SNAPSHOT)
    paper = load_paper()
    caps = {v: [t[10], t[11], t[12], t[13]] for v, t in paper.items()}   # overall_summary + 3 segment summaries
    test_mode = a.split == "9k"
    train_pairs, order, sel_q, all_q = test_sets() if test_mode else dev_sets()
    final_eval = final_test_eval if test_mode else final_dev_eval
    log = lambda r: print(json.dumps(r), flush=True)

    if a.check_ref:  # the eval path must reproduce the exported-feature result for plain X-Pool
        ref = CapVAVideo(()).to(dev)
        sd = torch.load(a.check_ref, map_location="cpu", weights_only=False)["state_dict"]
        miss, unexp = ref.load_state_dict(sd, strict=False)
        assert not unexp and all("position_ids" in k for k in miss), (miss, unexp)
        r, _ = final_eval(ref, order, all_q, caps, tok, a.workers)
        log(dict(check_ref=r))
        if test_mode:
            # The dev8k checkpoint never saw the 1K dev videos but was selected on dev, so its 1K-A
            # score is not a fixed reference number. Only check the scoring path is sane: a trained
            # X-Pool video branch on 1K-A sits near 45-46 (three-seed 45.5), fused near 51.
            assert 43.0 < r["video"]["R1"] < 48.5 and 48.0 < r["fused"]["R1"] < 53.0, r
        else:
            assert abs(r["fused"]["R1"] - 50.46) < 0.15, r
        del ref; torch.cuda.empty_cache()

    model = CapVAVideo(a.mods, pcl_lambda=a.pcl_lambda, pcl_rho=a.pcl_rho, him_gate=a.him_gate).to(dev)
    dl = torch.utils.data.DataLoader(Pairs(train_pairs, caps, "train"), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate(tok), pin_memory=True, drop_last=False, persistent_workers=True, prefetch_factor=4)

    # 1. no-op check on one batch, dropout off
    model.eval(); b = to_dev(next(iter(dl)))
    with torch.no_grad():
        B = b["video"].shape[0]
        q, w, m = model.text(b["text"], tokens=True); raw = model.frames(b["video"])
        c = model.caption_embs(b["caps"], B)
        s_on = model.scores(q, w, m, model.video_feats(raw, c))[0]
        him, wti = model.him, model.wti; model.him = model.wti = None
        s_off = model.scores(q, w, m, raw)[0]; model.him, model.wti = him, wti
    d0 = (s_on - s_off).abs().max().item(); log(dict(noop_max_abs_diff=d0)); assert d0 < 1e-5, d0

    gates = [p for n, p in model.named_parameters() if n in ("mga_g", "him_g")]
    clip_p = [p for n, p in model.named_parameters() if n.startswith("clip.")]
    pool_p = [p for n, p in model.named_parameters() if n.startswith("pool_frames.")]
    mod_p = [p for n, p in model.named_parameters() if not n.startswith(("clip.", "pool_frames.")) and n not in ("mga_g", "him_g")]
    groups = [{"params": clip_p, "lr": a.clip_lr}, {"params": pool_p, "lr": a.pool_lr}]
    if mod_p: groups.append({"params": mod_p, "lr": a.mod_lr})
    if gates: groups.append({"params": gates, "lr": a.gate_lr, "weight_decay": 0.0})
    opt = AdamW(groups, weight_decay=a.wd)
    total = len(dl) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = CLIPLoss()
    eval_at = set(np.linspace(0, len(dl) - 1, a.evals_per_epoch + 1, dtype=int)[1:].tolist())
    window, best_w, hist = deque(maxlen=5), -1.0, []
    # Gradient clipping. Upstream X-Pool clips the global norm of its whole model to 1.0; with new
    # modules attached, their gradients enter that same norm, so a large module gradient scales the
    # backbone's gradients down and the backbone trains at a smaller effective lr than upstream.
    # --clip-split clips the backbone (clip.* + pool_frames.*) exactly as upstream and the modules
    # separately, so the backbone update is identical to plain X-Pool's.
    base_p = clip_p + pool_p
    other_p = mod_p + gates
    log(dict(start=True, mods=a.mods, steps_per_epoch=len(dl), clip_split=a.clip_split,
             params_new_M=round(sum(p.numel() for p in mod_p) / 1e6, 2)))

    for ep in range(1, a.epochs + 1):
        model.train(); te = time.time()
        for step, b in enumerate(dl):
            loss = model.loss(to_dev(b), loss_fn)
            loss.backward()
            if a.clip_split:
                gn = torch.nn.utils.clip_grad_norm_(base_p, 1.0)
                if other_p: torch.nn.utils.clip_grad_norm_(other_p, 1.0)
            else:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            torch.clamp_(model.clip.logit_scale.data, max=math.log(100))
            if step % 100 == 0:
                log(dict(epoch=ep, step=step, loss=round(loss.item(), 4), gnorm=round(float(gn), 3),
                         **({"g": round(model.mga_g.item(), 4)} if model.mga_g is not None else {}),
                         **({"him_g": round(model.him_g.item(), 4)} if model.him_g is not None else {})))
            if step in eval_at:
                model.eval()
                fr = encode_videos(model, order, caps, tok, a.workers)
                q, w, m = encode_queries(model, sel_q, tok)
                r1 = metrics(score_matrix(model, q, w, m, fr))["R1"]
                window.append(r1); wa = sum(window) / len(window)
                rec = dict(epoch=ep, step=step, **{("test_R1" if test_mode else "dev_R1"): round(r1, 2)}, window=round(wa, 2))
                if wa > best_w:
                    best_w = wa; rec["best"] = True
                    torch.save(model.state_dict(), os.path.join(a.out, "model_best.pt"))
                hist.append(rec); log(rec); model.train()
        log(dict(epoch_done=ep, epoch_s=round(time.time() - te, 1)))

    model.load_state_dict(torch.load(os.path.join(a.out, "model_best.pt")))
    r, s = final_eval(model, order, all_q, caps, tok, a.workers)
    key = "test_video_sims.pt" if test_mode else "dev_video_sims.pt"
    torch.save(s, os.path.join(a.out, key))
    out = dict(args=vars(a), best_window=best_w, **{("final_test" if test_mode else "final_dev"): r}, history=hist,
               seconds=round(time.time() - t0, 1), gate=model.mga_g.item() if model.mga_g is not None else None,
               him_gate=model.him_g.item() if model.him_g is not None else None)
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log(dict(**{("final_test" if test_mode else "final_dev"): r}, best_window=best_w, gate=out["gate"]))


if __name__ == "__main__":
    main()
