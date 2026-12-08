"""Fuse X-Pool video sims with frozen caption-branch sims on MSR-VTT 1K-A.
Primary weight is fixed before looking at test: Cap4Video's published 0.73/0.27 split,
i.e. score = 0.73*video + 0.27*caption. The weight sweep is a test-set diagnostic only."""
import json, sys, torch
v = torch.load(sys.argv[1]); c = torch.load(sys.argv[2])
assert v["ids"] == c["ids"], "id order mismatch"
sv, sc = v["sims"].float(), c["sims"].float()
def metrics(s):
    pos = s.diagonal()[:, None]; r = (s > pos).sum(1)
    t2v = dict(R1=(r == 0).float().mean().item()*100, R5=(r < 5).float().mean().item()*100,
               R10=(r < 10).float().mean().item()*100, MdR=r.float().median().item()+1, MnR=r.float().mean().item()+1)
    st = s.t(); pos = st.diagonal()[:, None]; r = (st > pos).sum(1)
    v2t = dict(R1=(r == 0).float().mean().item()*100, R5=(r < 5).float().mean().item()*100, R10=(r < 10).float().mean().item()*100)
    return dict(T2V=t2v, V2T=v2t)
# Per-query standardization (subtract mean, divide by std over the 1,000 videos) so that
# scores on different scales (cosine vs. an unnormalized cross-encoder logit) mix at the
# intended 0.73/0.27 ratio. The raw-sum line is kept so earlier results stay reproducible.
z = lambda s: (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True)
out = dict(video=metrics(sv), caption=metrics(sc), fused_cap4video_0p27=metrics(0.73*sv + 0.27*sc),
           fused_zscore_0p27=metrics(0.73*z(sv) + 0.27*z(sc)),
           scale_std=dict(video=sv.std().item(), caption=sc.std().item()),
           sweep_test_diagnostic={f"{w:.2f}": metrics((1-w)*sv + w*sc)["T2V"]["R1"] for w in [i/20 for i in range(0, 11)]})
json.dump(out, open(sys.argv[3], "w"), indent=1)
r = out["scale_std"]["caption"] / out["scale_std"]["video"]
if not 0.2 < r < 5:
    print(f"WARNING: caption score std is {r:.1f}x the video std; use fused_zscore_0p27, not the raw sum")
for k in ("video", "caption", "fused_cap4video_0p27", "fused_zscore_0p27"):
    print(k, {d: {m: round(x, 2) for m, x in out[k][d].items()} for d in ("T2V", "V2T")})
print("sweep (caption weight -> T2V R@1, test diagnostic):", out["sweep_test_diagnostic"])
