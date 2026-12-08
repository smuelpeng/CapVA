"""X-Pool video backbone trained on 8K videos, validated on the 1K dev split.

Same as xpool-repro/fast/launch_fast.py (upstream X-Pool bc88718 + frame cache + GPU eval),
with one change to the data: the 1,000 dev videos (common.dev_split) are removed from the
9K training pairs, and the validation set that upstream reads from MSRVTT_JSFUSION_test.csv
is replaced by those dev videos, one query each (the first annotation of each video in
MSRVTT_data.json). model_best is therefore chosen on dev, never on 1K-A, and the checkpoint
can be used to select CapVA modules on dev without leakage.
usage: FRAME_CACHE=... CLIP_SNAPSHOT=... python launch_dev8k.py XPOOL_DIR train.py ARGS
"""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
from common import CODE, msrvtt, dev_split

FAST = os.path.join(CODE, "xpool_repro", "fast", "launch_fast.py")
root, script, *args = sys.argv[1:]
train_ids, train_sents, _ = msrvtt(root)
DEV = set(dev_split(train_ids))
first = {}
for v, c in train_sents:
    if v in DEV:
        first.setdefault(v, c)
DEV_ROWS = sorted(first.items(), key=lambda x: int(x[0][5:]))
assert len(DEV_ROWS) == 1000

# run launch_fast.py up to (not including) its final runpy call, then patch the dataset
src = open(FAST).read()
tail = 'runpy.run_path(script, run_name="__main__")'
assert src.rstrip().endswith(tail)
sys.argv = [FAST, root, script, *args]
g = {"__file__": FAST, "__name__": "__fastlaunch__"}
exec(compile(src.rstrip()[: -len(tail)], FAST, "exec"), g)

import pandas as pd
from datasets import msrvtt_dataset
_init = msrvtt_dataset.MSRVTTDataset.__init__
def _init_dev(self, config, split_type="train", img_transforms=None):
    _init(self, config, split_type, img_transforms)
    if split_type == "train":
        n = len(self.all_train_pairs)
        self.train_vids = [v for v in self.train_vids if v not in DEV]
        self.all_train_pairs = [p for p in self.all_train_pairs if p[0] not in DEV]
        assert len(self.train_vids) == 8000 and len(self.all_train_pairs) == 160000, (n, len(self.all_train_pairs))
    else:
        self.test_df = pd.DataFrame({"video_id": [v for v, _ in DEV_ROWS], "sentence": [c for _, c in DEV_ROWS]})
msrvtt_dataset.MSRVTTDataset.__init__ = _init_dev

print(json.dumps({"dev8k": True, "train_videos": 8000, "valid": "dev1k, first query per video"}), flush=True)
g["runpy"].run_path(script, run_name="__main__")
