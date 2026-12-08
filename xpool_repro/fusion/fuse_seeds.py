"""Fuse caption-branch 1K-A scores with the video scores of all three X-Pool seeds
(final model_best). Weight fixed at 0.27 (Cap4Video). Reports per-seed and mean T2V R@1.
usage: python fuse_seeds.py NAME=CAPTION_SIMS.pt [...]"""
import sys, torch
import os
R = os.path.join(os.environ.get("CAPVA_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs")), "xpool-repro")
seeds = [24, 0, 42]
V = {s: torch.load(f"{R}/fusion/video_sims_final_seed{s}.pt") for s in seeds}
ids = V[24]["ids"]; assert all(V[s]["ids"] == ids for s in seeds)
z = lambda s: (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True)
def r(s):
    k = (s > s.diagonal()[:, None]).sum(1)
    return 100 * (k == 0).float().mean().item(), 100 * (k < 5).float().mean().item()
def row(name, f):
    vals = [r(f(V[s]["sims"].float())) for s in seeds]
    m1 = sum(v[0] for v in vals) / 3; m5 = sum(v[1] for v in vals) / 3
    print(f"{name:<34}" + "".join(f"{v[0]:>8.1f}" for v in vals) + f"{m1:>9.2f}{m5:>9.2f}")
print(f"{'fusion (T2V)':<34}" + "".join(f"{'s'+str(s)+' R1':>8}" for s in seeds) + f"{'mean R1':>9}{'mean R5':>9}")
row("video only", lambda v: v)
for spec in sys.argv[1:]:
    name, p = spec.split("=", 1)
    c = torch.load(p); assert c["ids"] == ids, p; sc = c["sims"].float()
    row(name + " (raw 0.27)", lambda v: 0.73 * v + 0.27 * sc)
    row(name + " (z 0.27)", lambda v: 0.73 * z(v) + 0.27 * z(sc))
