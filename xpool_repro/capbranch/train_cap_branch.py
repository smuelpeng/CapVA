"""Caption branch on a frozen CLIP text encoder, trained on text only.

The query and the K=9 generated captions of each video are encoded once by the original
(frozen) OpenAI CLIP text tower. Only an X-Pool attention pool (`cap_pool`: upstream
modules/transformer.py, identity init, dropout 0.3) is trained, with the upstream CLIP
loss at a fixed logit scale of 100 (CLIP's pretrained value). No gradient reaches the
video branch, so the X-Pool video model is reused unchanged and fused at test time.

Protocol
- Epoch selection: train on 8,000 of the 9K training videos, pick the epoch with the best
  T2V R@1 on the remaining 1,000 (fixed by sorted SHA-256 of the video id; all 20 queries
  per video, multi-query T2V).
- Final model: same recipe on all 9,000 videos, checkpoint at the selected epoch.
- Test: 1K-A caption-branch score matrix saved for fusion. The 1K-A set is not used for
  any choice here.
usage: python train_cap_branch.py --xpool XPOOL_DIR --captions CAPS.jsonl.gz --clip SNAPSHOT --out OUT
"""
import argparse, csv, gzip, hashlib, json, math, os, random, sys, time, types
import numpy as np, torch

FIELDS = ["overall_summary", "event_summary", "actions_summary",
          "characters_summary", "scene_summary", "objects_summary"]
K = len(FIELDS) + 3


def load_caps(path, fields=FIELDS):
    out = {}
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        o = r["overall"]; base = (o.get("overall_summary") or "").strip()
        assert base, r["video_id"]
        t = [(o.get(f) or "").strip() or base for f in fields]
        t += [(s["fields"].get("summary") or "").strip() or base for s in r["segments"]]
        assert len(t) == len(fields) + 3
        out[r["video_id"]] = t
    return out


def load_list_caps(path):
    """{video_id: [captions]} from files with a 'captions' list per row (Qwen search/temporal sets).
    Accepts plain .jsonl as well as .jsonl.gz."""
    out = {}
    for line in (gzip.open if path.endswith(".gz") else open)(path, "rt"):
        r = json.loads(line)
        out[r["video_id"]] = [c.strip() for c in r["captions"] if c and c.strip()]
    return out


def build_caps(a):
    """Per-video text list: paper fields (unless --fields none) + every --extra list file.
    Videos with fewer texts are padded by cycling their own texts, so K is fixed."""
    srcs = []
    if a.fields != "none":
        fields = a.fields.split(",")
        srcs.append(load_caps(a.captions, fields))
    for path in a.extra:
        srcs.append(load_list_caps(path))
    vids = set(srcs[0])
    for s in srcs[1:]:
        vids &= set(s)
    assert len(vids) == 10000, len(vids)
    caps = {}
    for v in vids:
        t = []
        for s in srcs:
            t += s[v]
        caps[v] = t
    k = max(len(t) for t in caps.values())
    for v, t in caps.items():
        assert t, v
        caps[v] = (t * k)[:k] if len(t) < k else t
    return caps, k


@torch.no_grad()
def encode(clip, tok, texts, dev, bs=1024):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=77)
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(clip.text_projection(clip.text_model(**b).pooler_output).float())
    return torch.cat(out)


def pooled_sims(pool, q, caps, chunk=50):
    """sims[t, v] = cos(q_t, pool(q_t, caps_v)), as X-Pool's own scoring."""
    qn = q / q.norm(dim=-1, keepdim=True)
    s = torch.empty(q.shape[0], caps.shape[0], device=q.device)
    for i in range(0, caps.shape[0], chunk):
        p = pool(q, caps[i:i + chunk]); p = p / p.norm(dim=-1, keepdim=True)
        s[:, i:i + chunk] = torch.einsum("td,vtd->tv", qn, p)
    return s


def t2v_r1(sims, q_vid_idx):
    """Rank of each query's own video among all candidates (ties: optimistic, like argsort)."""
    pos = sims.gather(1, q_vid_idx[:, None])
    rank = (sims > pos).sum(1)
    return dict(R1=100 * (rank == 0).float().mean().item(), R5=100 * (rank < 5).float().mean().item(),
                R10=100 * (rank < 10).float().mean().item())


def train(pool_cls, cfg, pairs, qemb, cemb, a, dev, eval_fn=None):
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    pool = pool_cls(cfg).to(dev)
    from modules.optimization import AdamW, get_cosine_schedule_with_warmup
    from modules.loss import CLIPLoss
    from modules.metrics import sim_matrix_training
    opt = AdamW(pool.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(pairs) // a.bs + (len(pairs) % a.bs > 0)
    total = steps_per_epoch * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = CLIPLoss(); scale = torch.tensor(math.log(100.0), device=dev)
    hist, states = [], []
    for ep in range(1, a.epochs + 1):
        pool.train(); perm = torch.randperm(len(pairs)); tl = 0.0
        for s in range(steps_per_epoch):
            idx = pairs[perm[s * a.bs:(s + 1) * a.bs]]
            q = qemb[idx[:, 0]]; c = cemb[idx[:, 1]]
            loss = loss_fn(sim_matrix_training(q, pool(q, c), "transformer"), scale)
            loss.backward(); torch.nn.utils.clip_grad_norm_(pool.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tl += loss.item()
        rec = dict(epoch=ep, train_loss=tl / steps_per_epoch)
        if eval_fn is not None:
            pool.eval(); rec.update(eval_fn(pool)); pool.train()
        hist.append(rec); print(json.dumps(rec), flush=True)
        states.append({k: v.detach().cpu().clone() for k, v in pool.state_dict().items()})
    return pool, hist, states


def main():
    ap = argparse.ArgumentParser()
    for k in ("--xpool", "--captions", "--clip", "--out"): ap.add_argument(k, required=True)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--wd", type=float, default=0.2)
    ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--seed", type=int, default=24)
    ap.add_argument("--dev-videos", type=int, default=1000)
    ap.add_argument("--fields", default=",".join(FIELDS), help="comma-separated overall fields (+3 segment summaries), or 'none'")
    ap.add_argument("--extra", action="append", default=[], help="extra caption file with a 'captions' list per video; repeatable")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.xpool)
    from modules.transformer import Transformer
    from transformers import CLIPModel, CLIPTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    d = os.path.join(a.xpool, "data", "MSRVTT")
    train_ids = sorted(set(r["video_id"] for r in csv.DictReader(open(os.path.join(d, "MSRVTT_train.9k.csv")))))
    test = list(csv.DictReader(open(os.path.join(d, "MSRVTT_JSFUSION_test.csv"))))
    sents = [(s["video_id"], s["caption"]) for s in json.load(open(os.path.join(d, "MSRVTT_data.json")))["sentences"]]
    tr_set = set(train_ids); train_sents = [(v, c) for v, c in sents if v in tr_set]
    assert len(train_ids) == 9000 and len(train_sents) == 180000 and len(test) == 1000
    dev_ids = set(sorted(train_ids, key=lambda v: hashlib.sha256(v.encode()).hexdigest())[:a.dev_videos])

    caps, k = build_caps(a)
    vids = sorted(caps, key=lambda v: int(v[5:])); vidx = {v: i for i, v in enumerate(vids)}
    clip = CLIPModel.from_pretrained(a.clip).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(a.clip)
    cemb = encode(clip, tok, [c for v in vids for c in caps[v]], dev).view(len(vids), k, -1)
    qemb = encode(clip, tok, [c for _, c in train_sents], dev)
    temb = encode(clip, tok, [r["sentence"] for r in test], dev)
    del clip; torch.cuda.empty_cache()
    print(json.dumps(dict(encoded_s=round(time.time() - t0, 1), captions=list(cemb.shape))), flush=True)

    q_vid = torch.tensor([vidx[v] for v, _ in train_sents])
    pairs_all = torch.stack([torch.arange(len(train_sents)), q_vid], 1)
    is_dev = torch.tensor([v in dev_ids for v, _ in train_sents])
    cfg = types.SimpleNamespace(embed_dim=512, num_mha_heads=1, transformer_dropout=a.dropout)

    dev_vids = sorted(dev_ids, key=lambda v: int(v[5:])); dpos = {v: i for i, v in enumerate(dev_vids)}
    dq = qemb[is_dev.to(qemb.device)]
    dq_vid = torch.tensor([dpos[v] for v, _ in train_sents if v in dev_ids], device=dev)
    dcaps = cemb[torch.tensor([vidx[v] for v in dev_vids], device=dev)]
    @torch.no_grad()
    def dev_eval(pool):
        return {"dev_" + k: v for k, v in t2v_r1(pooled_sims(pool, dq, dcaps), dq_vid).items()}

    _, sel_hist, _ = train(Transformer, cfg, pairs_all[~is_dev], qemb, cemb, a, dev, dev_eval)
    best_ep = max(sel_hist, key=lambda r: r["dev_R1"])["epoch"]
    print(json.dumps(dict(selected_epoch=best_ep)), flush=True)

    pool, full_hist, states = train(Transformer, cfg, pairs_all, qemb, cemb, a, dev)
    pool.load_state_dict(states[best_ep - 1]); pool.eval()
    test_vids = [r["video_id"] for r in test]
    tcaps = cemb[torch.tensor([vidx[v] for v in test_vids], device=dev)]
    with torch.no_grad():
        sc = pooled_sims(pool, temb, tcaps).cpu()
    torch.save(dict(ids=test_vids, sims=sc), os.path.join(a.out, "caption_sims_1ka.pt"))
    torch.save(states[best_ep - 1], os.path.join(a.out, "cap_pool.pt"))
    diag = t2v_r1(sc, torch.arange(len(test_vids)))
    json.dump(dict(args=vars(a), selection=sel_hist, selected_epoch=best_ep, full=full_hist,
                   test_caption_only_T2V=diag, captions_K=k, fields=a.fields, extra=a.extra,
                   seconds=round(time.time() - t0, 1)),
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(dict(test_caption_only_T2V=diag, seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
