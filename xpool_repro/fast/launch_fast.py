"""Upstream X-Pool (bc88718) with two speed patches; model, loss, optimizer, schedule,
augmentation, checkpoint selection and metrics stay upstream code.

1. Data: MSRVTTDataset reads 12 'uniform' frames from a uint8 cache built by
   build_frame_cache.py (cv2-decoded, same indices as datasets/video_capture.py),
   then applies the same float/255 conversion and the same upstream transforms.
2. Eval: Trainer._valid_epoch_step encodes texts/videos as upstream, then pools and
   scores on the GPU in chunks. MSR-VTT test has one text per video, so upstream's
   per-video regrouping reduces to sims[t, v] = cos(text_t, pool(text_t, video_v)).
   Upstream metrics functions compute R@K from the resulting matrix.
usage: FRAME_CACHE=... CLIP_SNAPSHOT=... python launch_fast.py XPOOL_DIR train.py|test.py ARGS
"""
import json, os, runpy, sys, types
root, script, *args = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ["FRAME_CACHE"]
sys.argv = [os.path.join(here, "..", "launch_xpool.py"), root, script, *args]
# reuse the compat shims (ujson, tensorboard stub, local CLIP, HF 4.x features, datasets name)
src = open(sys.argv[0]).read().replace("runpy.run_path(script, run_name=\"__main__\")", "")
exec(compile(src, sys.argv[0], "exec"))

import numpy as np, torch
from datasets import msrvtt_dataset
from trainer import trainer as trainer_mod
from modules.metrics import sim_matrix_training

def _getitem(self, index):
    video_path, caption, video_id = self._get_vidpath_and_caption_by_index(index)
    assert self.config.video_sample_type == "uniform" and self.config.num_frames == 12
    frames = np.load(os.path.join(CACHE, video_id + ".npy"))          # T x H x W x C uint8 RGB
    imgs = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255  # as video_capture.py
    if self.img_transforms is not None:
        imgs = self.img_transforms(imgs)
    return {"video_id": video_id, "video": imgs, "text": caption}
msrvtt_dataset.MSRVTTDataset.__getitem__ = _getitem

CHUNK = int(os.environ.get("EVAL_CHUNK", "100"))
@torch.no_grad()
def _valid(self, epoch, step, num_steps):
    self.model.eval()
    texts, frames, ids, total_val_loss = [], [], [], 0.0
    for _, data in enumerate(self.valid_data_loader):
        data["text"] = self.tokenizer(data["text"], return_tensors="pt", padding=True, truncation=True)
        data["text"] = {k: v.to(self.device, non_blocking=True) for k, v in data["text"].items()}
        data["video"] = data["video"].to(self.device, non_blocking=True)
        t, v, vp = self.model(data, return_all_frames=True)
        total_val_loss += self.loss(sim_matrix_training(t, vp, self.pooling_type), self.model.clip.logit_scale).item()
        texts.append(t); frames.append(v); ids += list(data["video_id"])
    t = torch.cat(texts); v = torch.cat(frames)
    assert len(set(ids)) == len(ids), "fast eval assumes one text per video (MSR-VTT 1K-A)"
    tn = t / t.norm(dim=-1, keepdim=True)
    sims = torch.empty(len(ids), len(ids), device=self.device)
    pool = self.model.pool_frames
    for s in range(0, v.shape[0], CHUNK):               # videos chunk: out = vids x texts x d
        p = pool(t, v[s:s + CHUNK])
        p = p / p.norm(dim=-1, keepdim=True)
        sims[:, s:s + CHUNK] = torch.einsum("td,vtd->tv", tn, p)
    # upstream layout for t2v/v2t metrics: num_vids x max_text_per_vid(=1) x num_vids
    res = self.metrics(sims.cpu().unsqueeze(1))
    for m in res: self.window_metric[m].append(res[m])
    for m in self.window_metric: res[m + "-window"] = np.mean(self.window_metric[m])
    print(f"-----Val Epoch: {epoch}, dl: {step}/{num_steps}-----\n",
          f"R@1: {res['R1']} (window: {res['R1-window']})\n",
          f"R@5: {res['R5']} (window: {res['R5-window']})\n",
          f"R@10: {res['R10']} (window: {res['R10-window']})\n",
          f"MedR: {res['MedR']} (window: {res['MedR-window']})\n",
          f"MeanR: {res['MeanR']} (window: {res['MeanR-window']})\n",
          f"Loss: {total_val_loss / len(self.valid_data_loader)}", flush=True)
    res["loss_val"] = total_val_loss / len(self.valid_data_loader)
    dump = os.environ.get("SIMS_DUMP")
    if dump: torch.save({"ids": ids, "sims": sims.cpu()}, dump)
    return res
trainer_mod.Trainer._valid_epoch_step = _valid

from torch.utils import data as tud
_DL = tud.DataLoader
class FastDL(_DL):
    def __init__(self, *a, **k):
        k.setdefault("pin_memory", True)
        if k.get("num_workers", 0) > 0:
            k.setdefault("persistent_workers", True); k.setdefault("prefetch_factor", 4)
        super().__init__(*a, **k)
import datasets.data_factory as df_mod
df_mod.DataLoader = FastDL

print(json.dumps({"fast": True, "frame_cache": CACHE, "eval_chunk": CHUNK}), flush=True)
runpy.run_path(script, run_name="__main__")
