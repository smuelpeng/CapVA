"""Run upstream X-Pool (commit bc88718) unchanged, with runtime shims for a newer stack.
Shims: ujson -> stdlib json; CLIP weights from a local snapshot; get_*_features return tensors.
usage: python launch_xpool.py <xpool_dir> <train.py|test.py> [args...]
"""
import json, os, runpy, sys, types
root, script, *args = sys.argv[1:]
CLIP = os.environ["CLIP_SNAPSHOT"]
sys.modules.setdefault("ujson", json)
try:
    import torch.utils.tensorboard.writer  # noqa: F401
except Exception:  # tensorboard not installed; run with --no_tensorboard
    stub = types.ModuleType("torch.utils.tensorboard.writer"); stub.SummaryWriter = None
    sys.modules["torch.utils.tensorboard"] = types.ModuleType("torch.utils.tensorboard")
    sys.modules["torch.utils.tensorboard.writer"] = stub
import torch, transformers
from transformers import CLIPModel, CLIPTokenizer
def _local(orig):
    def f(name, *a, **k):
        if name == "openai/clip-vit-base-patch32":
            name = CLIP
        k.pop("TOKENIZERS_PARALLELISM", None)
        return orig(name, *a, **k)
    return f
CLIPModel.from_pretrained = _local(CLIPModel.from_pretrained)
CLIPTokenizer.from_pretrained = _local(CLIPTokenizer.from_pretrained)
# Same math as transformers 4.x get_*_features: projection of the pooled (EOT / CLS) output.
def _text(self, input_ids=None, attention_mask=None, **k):
    return self.text_projection(self.text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output)
def _image(self, pixel_values=None, **k):
    return self.visual_projection(self.vision_model(pixel_values=pixel_values).pooler_output)
CLIPModel.get_text_features = _text
CLIPModel.get_image_features = _image
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{"weights_only": False, **k})
os.chdir(root); sys.path.insert(0, root)
# HF `datasets` (pulled in by transformers) would shadow X-Pool's local datasets/ package.
for name in [m for m in sys.modules if m == "datasets" or m.startswith("datasets.")]:
    del sys.modules[name]
# X-Pool's datasets/ has no __init__.py (namespace package); an installed regular
# package of the same name always wins, so bind the name to X-Pool's directory directly.
_local_ds = types.ModuleType("datasets")
_local_ds.__path__ = [os.path.join(root, "datasets")]
sys.modules["datasets"] = _local_ds
import datasets.data_factory  # noqa: E402,F401  fail here, before training, if shadowing persists
assert datasets.data_factory.__file__.startswith(root), datasets.data_factory.__file__
sys.argv = [script, *args]
print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "clip": CLIP}), flush=True)
runpy.run_path(script, run_name="__main__")
