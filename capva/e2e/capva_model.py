"""CapVA video branch trained end to end: X-Pool + HIM + QV-MGA (Cap4Video/DRL WTI) + PCL-Q-cross.

All modules off  -> exactly upstream X-Pool (CLIPTransformer): same CLIP calls, same pool.
Each module on   -> starts as a no-op (zero-initialized output layers / gate = 0), so the
                    model at step 0 scores exactly like X-Pool; training decides how much it adds.

  frames  = CLIP image features (B, 12, d)
  HIM     frames <- frames + CoAttn_seg(frames_s, seg caption_s) ; frames <- frames + CoAttn_all(frames, overall caption)
            (Cap4Video's single co-attention layer, applied per segment then globally; output projections zero-init)
  S_QV    = cos(q, XPool(q, frames)) + g * WTI(query tokens, frames)      g = 0 at init, own learning rate
            WTI (Cap4Video `interaction=wti`, from DRL): token-frame cosine matrix, max over frames for each
            word and max over words for each frame, weighted by learned softmax weights, the two directions averaged.
  PCL     training-only loss, CapVA Eq. 12-13 (capva_modules.pcl_loss), lambda * L_PCL on the hardest rho of the batch
Captions for HIM/PCL are encoded by the same (trainable) CLIP text tower as the queries.
"""
import math, os, sys, types
import torch, torch.nn as nn, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here))
from common import XPOOL, CLIP_SNAPSHOT
sys.path.insert(0, XPOOL)
from modules.transformer import Transformer  # upstream X-Pool pool
import capva_modules as M


def zero_(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


class CoAttn(nn.Module):
    """x <- x + Attn(LN(x), LN([x; c]))  (frames query over frames + captions).

    zero_out zero-inits out_proj so the block starts as the identity. A gated HIM must pass
    zero_out=False: with both the block and the gate at zero, (HIM(x) - x) is identically zero,
    so the gate's gradient is zero too and it can never leave 0 (the bug in the first allgate run).
    """
    def __init__(self, d=512, heads=8, dropout=0.1, zero_out=True):
        super().__init__()
        self.ln_x, self.ln_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        if zero_out:
            zero_(self.attn.out_proj)

    def forward(self, x, c):
        h = self.ln_x(x)
        kv = torch.cat([h, self.ln_c(c)], 1)
        return x + self.attn(h, kv, kv, need_weights=False)[0]


class HIM(nn.Module):
    def __init__(self, segments=3, d=512, zero_out=True):
        super().__init__()
        self.S = segments
        self.seg, self.all = CoAttn(d, zero_out=zero_out), CoAttn(d, zero_out=zero_out)

    def forward(self, frames, seg_caps, overall_cap):
        """frames (B, F, d); seg_caps (B, S, d); overall_cap (B, d)."""
        B, Fr, d = frames.shape
        x = self.seg(frames.reshape(B * self.S, Fr // self.S, d), seg_caps.reshape(B * self.S, 1, d)).view(B, Fr, d)
        return self.all(x, overall_cap[:, None])


class WTI(nn.Module):
    """Cap4Video / DRL weighted token-wise interaction; weights start uniform (last layer zero-init)."""
    def __init__(self, d=512):
        super().__init__()
        self.tw = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), zero_(nn.Linear(2 * d, 1)))
        self.vw = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), zero_(nn.Linear(2 * d, 1)))

    def forward(self, wtok, wmask, frames):
        """wtok (Bq, L, d), wmask (Bq, L) bool, frames (Bv, F, d) -> (Bq, Bv)."""
        tw = self.tw(wtok).squeeze(-1).masked_fill(~wmask, float("-inf")).softmax(-1)   # (Bq, L)
        vw = self.vw(frames).squeeze(-1).softmax(-1)                                     # (Bv, F)
        w = F.normalize(wtok, dim=-1); f = F.normalize(frames, dim=-1)
        s = torch.einsum("ald,bfd->ablf", w, f)                                          # (Bq, Bv, L, F)
        t2v = s.max(-1).values.masked_fill(~wmask[:, None], 0)                           # each word: best frame
        t2v = (t2v * tw[:, None]).sum(-1)
        v2t = s.masked_fill(~wmask[:, None, :, None], float("-inf")).max(-2).values      # each frame: best word
        v2t = (v2t * vw[None]).sum(-1)
        return 0.5 * (t2v + v2t)


class CapVAVideo(nn.Module):
    def __init__(self, mods=(), dropout=0.3, pcl_lambda=0.5, pcl_rho=0.1, him_gate=False):
        super().__init__()
        from transformers import CLIPModel
        self.clip = CLIPModel.from_pretrained(CLIP_SNAPSHOT)
        self.pool_frames = Transformer(types.SimpleNamespace(embed_dim=512, num_mha_heads=1, transformer_dropout=dropout))
        self.mods = set(mods)
        # gated HIM: the gate is the no-op, so the blocks must NOT also be zero-init (see CoAttn)
        self.him = HIM(zero_out=not him_gate) if "him" in self.mods else None
        # gate on HIM's residual: at 0 the module is gone, so training can drop it; without the gate
        # HIM rewrites the frame features outright and a harmful rewrite cannot be undone.
        self.him_g = nn.Parameter(torch.zeros(())) if ("him" in self.mods and him_gate) else None
        self.wti = WTI() if "mga" in self.mods else None
        self.mga_g = nn.Parameter(torch.zeros(())) if "mga" in self.mods else None
        self.pcl = M.PCLQCross() if "pcl" in self.mods else None
        self.pcl_lambda, self.pcl_rho = pcl_lambda, pcl_rho

    # --- encoders: identical calls to the launch_xpool.py shims (projection of the pooled output)
    def text(self, tok, tokens=False):
        o = self.clip.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        s = self.clip.text_projection(o.pooler_output)
        if not tokens:
            return s
        return s, self.clip.text_projection(o.last_hidden_state), tok["attention_mask"].bool()

    def frames(self, video):
        B, Fr = video.shape[:2]
        x = self.clip.visual_projection(self.clip.vision_model(pixel_values=video.flatten(0, 1)).pooler_output)
        return x.view(B, Fr, -1)

    def caption_embs(self, cap_tok, B):
        """cap_tok holds 4 texts per video in order [overall, seg1, seg2, seg3] -> (B, 4, d)."""
        return self.text(cap_tok).view(B, 4, -1)

    def video_feats(self, frames, caps):
        if self.him is not None:
            h = self.him(frames, caps[:, 1:], caps[:, 0])
            frames = frames + self.him_g * (h - frames) if self.him_g is not None else h
        return frames

    def scores(self, q, wtok, wmask, frames):
        """(Bq, Bv) S_QV, plus the cosine part and pooled vectors (Bv, Bq, d) for PCL."""
        p = self.pool_frames(q, frames)
        cos = F.cosine_similarity(q[None], p, dim=-1).t()
        s = cos if self.wti is None else cos + self.mga_g * self.wti(wtok, wmask, frames)
        return s, cos, p

    def loss(self, batch, loss_fn):
        B = batch["video"].shape[0]
        need_tok = self.wti is not None
        out = self.text(batch["text"], tokens=need_tok)
        q, wtok, wmask = (out if need_tok else (out, None, None))
        caps = self.caption_embs(batch["caps"], B) if (self.him is not None or self.pcl is not None) else None
        fr = self.video_feats(self.frames(batch["video"]), caps)
        s, cos, p = self.scores(q, wtok, wmask, fr)
        loss = loss_fn(s, self.clip.logit_scale)
        if self.pcl is not None:
            r = self.pcl(q, caps)
            c = caps[:, 0]
            qc = F.normalize(q, dim=-1) @ F.normalize(c, dim=-1).t()
            vpos = p[torch.arange(B), torch.arange(B)]
            lp = M.pcl_loss(cos, r, vpos, qc, c, self.pcl_rho, self.clip.logit_scale.exp())
            loss = loss + self.pcl_lambda * lp
        return loss
