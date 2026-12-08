"""Export everything the head-level experiments need from one trained X-Pool backbone.

From the backbone checkpoint (CLIP fine-tuned end to end + X-Pool pool_frames):
- frames   (10000, 12, 512) fp16  projected CLIP frame embeddings, test transform
            (Resize 224 bicubic + CenterCrop + Normalize, as upstream clip_test), all videos
- qsent    (N, 512) fp32          projected query embeddings (EOT), N = 180,000 train + 1,000 test
- qtok     (N, 32, 512) fp16      projected query token states, trimmed to 32 tokens with EOT last
- qlen     (N,)
- csent    (10000, 34, 512) fp16  captions through the FINE-TUNED text tower (joint space with
                                  frames; used by HIM and PCL, which mix captions with video)
- pool     pool_frames state_dict, logit_scale
Caption branch inputs (frozen original CLIP) are exported once by export_caption_feats().
The video ids are sorted by number (video0 ... video9999), the query order is
msrvtt()'s train_sents followed by the 1K-A test rows.
usage: python export_feats.py --ckpt model_best.pth --out feats_TAG.pt [--frozen-captions OUT]
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from common import CLIP_SNAPSHOT, FRAME_CACHE, msrvtt
from captions import load_captions

QLEN = CLEN = 32
MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)


def test_transform(frames_u8):
    """uint8 (T,H,W,3) -> float (T,3,224,224), identical to upstream clip_test on float/255."""
    from torchvision import transforms
    from PIL import Image
    x = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255
    x = transforms.Resize(224, interpolation=Image.BICUBIC)(x)
    x = transforms.CenterCrop(224)(x)
    return (x - MEAN) / STD


class Frames(torch.utils.data.Dataset):
    def __init__(self, vids): self.vids = vids
    def __len__(self): return len(self.vids)
    def __getitem__(self, i):
        return test_transform(np.load(os.path.join(FRAME_CACHE, self.vids[i] + ".npy")))


@torch.no_grad()
def text_states(clip, tok, texts, dev, maxlen, bs=1024):
    """sentence embedding (= projected EOT, as get_text_features), projected tokens, lengths."""
    sent, toks, lens = [], [], []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding="max_length", truncation=True, max_length=77)
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
            o = clip.text_model(**b)
            p = clip.text_projection(o.last_hidden_state)
            s = clip.text_projection(o.pooler_output)
        n = b["attention_mask"].sum(1)
        h = p[:, :maxlen].clone(); over = n > maxlen
        h[over, maxlen - 1] = p[torch.arange(len(n), device=dev), n - 1][over]
        sent.append(s.float().cpu()); toks.append(h.half().cpu()); lens.append(n.clamp(max=maxlen).cpu())
    return torch.cat(sent), torch.cat(toks), torch.cat(lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--out")
    ap.add_argument("--frozen-captions", help="also export frozen-CLIP caption/query sentence embeddings here")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from transformers import CLIPModel, CLIPTokenizer
    dev = torch.device("cuda"); t0 = time.time()
    train_ids, train_sents, test = msrvtt()
    queries = [c for _, c in train_sents] + [r["sentence"] for r in test]
    caps, K = load_captions()
    vids = sorted(caps, key=lambda v: int(v[5:]))
    flat_caps = [c for v in vids for c in caps[v]]
    tok = CLIPTokenizer.from_pretrained(CLIP_SNAPSHOT)

    if a.frozen_captions:
        clip = CLIPModel.from_pretrained(CLIP_SNAPSHOT).to(dev).eval()
        cs, ct, cl = text_states(clip, tok, flat_caps, dev, CLEN)
        qs, qt, ql = text_states(clip, tok, queries, dev, QLEN)
        torch.save(dict(vids=vids, K=K, csent=cs.view(len(vids), K, -1).half(), ctok=ct.view(len(vids), K, CLEN, -1),
                        clen=cl.view(len(vids), K), qsent=qs, qtok=qt, qlen=ql), a.frozen_captions)
        print(json.dumps(dict(frozen_captions=a.frozen_captions, s=round(time.time() - t0, 1))), flush=True)
        del clip; torch.cuda.empty_cache()

    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        clip = CLIPModel.from_pretrained(CLIP_SNAPSHOT)
        missing, unexpected = clip.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("clip.")}, strict=False)
        assert not unexpected and all("position_ids" in m for m in missing), (missing, unexpected)
        clip = clip.to(dev).eval()
        pool = {k[len("pool_frames."):]: v for k, v in sd.items() if k.startswith("pool_frames.")}
        dl = torch.utils.data.DataLoader(Frames(vids), batch_size=32, num_workers=a.workers, pin_memory=True)
        frames = []
        with torch.no_grad():
            for x in dl:
                B = x.shape[0]
                f = clip.visual_projection(clip.vision_model(pixel_values=x.view(-1, 3, 224, 224).to(dev)).pooler_output)
                frames.append(f.view(B, 12, -1).half().cpu())
        frames = torch.cat(frames)
        print(json.dumps(dict(frames=list(frames.shape), s=round(time.time() - t0, 1))), flush=True)
        qs, qt, ql = text_states(clip, tok, queries, dev, QLEN)
        cs, _, _ = text_states(clip, tok, flat_caps, dev, CLEN)
        torch.save(dict(ckpt=a.ckpt, vids=vids, K=K, frames=frames, qsent=qs, qtok=qt, qlen=ql,
                        csent=cs.view(len(vids), K, -1).half(), pool=pool,
                        logit_scale=sd["clip.logit_scale"].item()), a.out)
        print(json.dumps(dict(out=a.out, s=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
