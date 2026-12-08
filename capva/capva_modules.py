"""CapVA modules as residual additions to the baseline. With default init each one returns
exactly the baseline output, so adding a module can only change results through training,
and selection on dev (with epoch 0 = baseline as a candidate) cannot pick a worse model.

Shapes: q (B, d) query sentence embedding; qtok (B, L, d) + qmask (B, L) query tokens;
frames (V, F, d); caps (V, K, d) caption sentence embeddings in the same space as frames
(fine-tuned CLIP text tower); ctok/cmask caption tokens (frozen CLIP, caption branch only).

HIM     (Eq. 1-2)   frames -> frames + residual co-attention with segment and overall captions
QV-MGA  (Eq. 3-7)   S_QV = cos(q, XPool(q, frames)) + g * s_fine(qtok, frames), g = 0 at init
QC-HM   (Eq. 8-10)  caption vector = base + g * MLP(Norm(mean_i e_hat_i)), g = 0 at init
PCL-Q-cross (Eq. 12-13)  training-only loss on the hardest rho of the batch
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F


def zero_(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


class Block(nn.Module):
    """pre-norm transformer layer whose attention and MLP outputs start at zero (identity)."""
    def __init__(self, d=512, heads=8, dropout=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        zero_(self.attn.out_proj)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), zero_(nn.Linear(4 * d, d)))

    def forward(self, x, n_out=None, pad=None):
        """x (N, T, d); only the first n_out tokens are updated and returned (the rest are context)."""
        n_out = x.shape[1] if n_out is None else n_out
        h = self.n1(x)
        a, _ = self.attn(h[:, :n_out], h, h, key_padding_mask=pad, need_weights=False)
        y = x[:, :n_out] + a
        return y + self.mlp(self.n2(y))


class HIM(nn.Module):
    """f1: each segment's frames attend over [segment frames; segment caption];
    f2: all frames attend over [frames; whole-video captions]; f3: self-attention over frames.
    Only the frame stream is kept: the video branch scores frames, not captions."""
    def __init__(self, seg_slots, overall_slots, segments=3, d=512, dropout=0.1):
        super().__init__()
        self.seg_slots, self.overall_slots, self.S = list(seg_slots), list(overall_slots), segments
        self.f1, self.f2, self.f3 = Block(d, dropout=dropout), Block(d, dropout=dropout), Block(d, dropout=dropout)
        self.tag = nn.Parameter(torch.zeros(3, d))  # frame / segment caption / overall caption type embedding

    def forward(self, frames, caps):
        V, Fr, d = frames.shape
        x = frames.float(); caps = caps.float()
        seg = x.view(V * self.S, Fr // self.S, d)
        sc = caps[:, self.seg_slots].reshape(V * self.S, 1, d)
        # type tags only mark tokens inside attention; they are removed again from the frame stream
        x = self.f1(torch.cat([seg + self.tag[0], sc + self.tag[1]], 1), n_out=Fr // self.S).view(V, Fr, d) - self.tag[0]
        oc = caps[:, self.overall_slots]
        x = self.f2(torch.cat([x + self.tag[0], oc + self.tag[2]], 1), n_out=Fr) - self.tag[0]
        return self.f3(x)


def mga_fine(qtok, qmask, frames, tau, agg="mean"):
    """Eq. 4-6: word-frame cosine s_ij, softmax attention in each direction, then aggregation.
    qtok (B, L, d), frames (V, F, d) -> (B, V). agg='max' is the literal Eq. 6, 'mean' the DRL-style one."""
    w = F.normalize(qtok.float(), dim=-1); f = F.normalize(frames.float(), dim=-1)
    s = torch.einsum("bld,vfd->bvlf", w, f)
    m = qmask[:, None, :, None]
    a_wf = (s / tau).softmax(-1)                                    # each word over frames
    w2f = (a_wf * s).sum(-1)                                        # (B, V, L)
    a_fw = (s / tau).masked_fill(~m, float("-inf")).softmax(-2)     # each frame over words
    f2w = (a_fw * s).sum(-2)                                        # (B, V, F)
    mk = qmask[:, None, :].float()
    if agg == "max":
        w2f = w2f.masked_fill(mk == 0, float("-inf")).amax(-1); f2w = f2w.amax(-1)
    else:
        w2f = (w2f * mk).sum(-1) / mk.sum(-1); f2w = f2w.mean(-1)
    return 0.5 * (w2f + f2w)


class MGA(nn.Module):
    def __init__(self, d=512, agg="mean", tau=0.01):
        super().__init__()
        self.agg = agg
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        self.g = nn.Parameter(torch.zeros(()))
        self.wp, self.fp = nn.Linear(d, d), nn.Linear(d, d)
        for p in (self.wp, self.fp):
            nn.init.eye_(p.weight); nn.init.zeros_(p.bias)

    def forward(self, qtok, qmask, frames):
        return self.g * mga_fine(self.wp(qtok.float()), qmask, self.fp(frames.float()), self.log_tau.exp(), self.agg)


class QCHM(nn.Module):
    """caption-branch correction (Eq. 8-10): query tokens cross-attend over all caption tokens
    of a video; mean over query tokens, Norm, MLP -> vector added to the attention-pool vector
    through a scalar gate g = 0 at init (the ungated version grew to ~1.9x the base and lost 1 point)."""
    def __init__(self, d=512, heads=8, dropout=0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln_q, self.ln_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.g = nn.Parameter(torch.zeros(()))
        self.drop = nn.Dropout(dropout)

    def kv(self, ctok, cmask):
        """ctok (V, T, d) all caption tokens of each video concatenated."""
        y = self.ln_c(ctok.float()); V, T, _ = y.shape
        k = self.wk(y).view(V, T, self.h, self.dh).transpose(1, 2)
        v = self.wv(y).view(V, T, self.h, self.dh).transpose(1, 2)
        return k, v, cmask

    def forward(self, qtok, qmask, kv):
        k, v, cmask = kv
        B, L, d = qtok.shape
        q = self.wq(self.ln_q(qtok.float())).view(B, L, self.h, self.dh).transpose(1, 2)
        a = torch.einsum("qhld,vhmd->qvhlm", q, k) / math.sqrt(self.dh)
        a = a.masked_fill(~cmask[None, :, None, None, :], float("-inf")).softmax(-1)
        o = torch.einsum("qvhlm,vhmd->qvhld", self.drop(a), v).permute(0, 1, 3, 2, 4).reshape(B, k.shape[0], L, d)
        m = qmask[:, None, :, None].float()
        return self.g * self.mlp(self.norm((o * m).sum(2) / m.sum(2)))  # (B, V, d)


class PCLQCross(nn.Module):
    """r_i = q_i + CrossAttn(q_i, K(caps_i), V(caps_i)) (Eq. 12, residual so r = q at init)."""
    def __init__(self, d=512, heads=8):
        super().__init__()
        self.ln_q, self.ln_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        zero_(self.attn.out_proj)

    def forward(self, q, caps):
        a, _ = self.attn(self.ln_q(q.float())[:, None], self.ln_c(caps.float()), self.ln_c(caps.float()), need_weights=False)
        return q.float() + a[:, 0]


def pcl_loss(sims_qv, r, v_pos, sims_qc, c, rho, scale):
    """Eq. 13 on the rho fraction of the batch with the lowest positive query-video score.
    sims_qv (B, B) query-video cosines; v_pos (B, d) each query's own pooled video vector;
    sims_qc (B, B) query-caption cosines; c (B, d) caption vectors. The r-term replaces the
    positive in each row/column (matched denominator), so the loss is a proper InfoNCE."""
    B = sims_qv.shape[0]; n = max(1, int(round(rho * B)))
    hard = sims_qv.diagonal().topk(n, largest=False).indices
    rn = F.normalize(r[hard], dim=-1)
    def term(S, pos_vec):
        pos = (rn * F.normalize(pos_vec[hard], dim=-1)).sum(-1)               # s(r_i, X_i)
        ar = torch.arange(n, device=S.device)
        row = S[hard].clone(); row[ar, hard] = pos                            # s(Q_i, X_j), j != i
        col = S[:, hard].t().clone(); col[ar, hard] = pos                     # s(Q_j, X_i), j != i
        lab = hard
        return 0.5 * (F.cross_entropy(scale * row, lab) + F.cross_entropy(scale * col, lab))
    l = term(sims_qv, v_pos)
    if sims_qc is not None:
        l = 0.5 * (l + term(sims_qc, c))
    return l
