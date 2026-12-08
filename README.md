# CapVA

Code and captions for CapVA (*Caption-assisted video-text alignment*, JVCIR 119, 104879) on
MSR-VTT 9K / 1K-A with OpenAI CLIP ViT-B/32.

## Results

MSR-VTT 1K-A, text-to-video, as reported in the paper:

| Method | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| CapVA (ViT-B/32) | 51.1 | 76.7 | 85.5 |

## Layout

```
capva/                  CapVA model and training
  common.py             paths, 9K / 1K-A split, dev split
  captions.py           loads the 34 caption texts per video
  baseline.py           scoring, fusion, metrics
  capva_modules.py      HIM, QV-MGA, QC-HM, PCL-Q-cross
  export_feats.py       feature export from a trained backbone
  train_heads.py        module training on exported features
  backbone/             video backbone training
  e2e/                  end-to-end training and 1K-A evaluation
xpool_repro/            video branch (X-Pool) and caption branch
  launch_xpool.py       runs upstream X-Pool on current torch / transformers
  fast/                 frame cache and training
  capbranch/            caption branch
  fusion/               score fusion
  capgen/               caption generation (Qwen3-VL)
captions/               captions for all 10,000 MSR-VTT videos
```

## Setup

```bash
git clone https://github.com/layer6ai-labs/xpool third_party/xpool
(cd third_party/xpool && git checkout bc88718)
pip install -r requirements.txt

export VIDEOS=/path/to/MSRVTT/videos              # video0.mp4 ... video9999.mp4
export CAPVA_RUNS=/path/to/outputs                # checkpoints, features, score matrices
export CLIP_SNAPSHOT=openai/clip-vit-base-patch32 # or a local snapshot directory
```

All scripts source [env.sh](env.sh) and write under `$CAPVA_RUNS`.

## Training and evaluation

```bash
bash xpool_repro/fast/run_frame_cache.sh          # decode 12 frames per video once
bash xpool_repro/fast/run_fast.sh fast_seed24 24  # video branch (also seeds 0, 42)
bash xpool_repro/fusion/run_seeds.sh              # 1K-A video scores
bash xpool_repro/capbranch/run_new30b.sh          # caption branch + fusion on 1K-A
```

CapVA modules:

```bash
bash capva/backbone/run_dev8k.sh                  # backbone for module selection
bash capva/run_parity.sh                          # export features
bash capva/run_capbase.sh && bash capva/run_modules.sh
bash capva/e2e/run_e2e.sh pcl_mga pcl,mga         # end-to-end, e.g. PCL + QV-MGA
bash capva/e2e/run_eval_test.sh                   # 1K-A evaluation
```

The captions are already in `captions/`. To regenerate them, run
`xpool_repro/capgen/run_full.sh` and then `repair_and_eval.sh` (4 GPUs,
Qwen3-VL-30B-A3B-Instruct). The file formats are described in [captions/README.md](captions/README.md).

## Acknowledgements

Built on [X-Pool](https://github.com/layer6ai-labs/xpool) and [OpenAI CLIP](https://github.com/openai/CLIP).
Captions were generated with Qwen2.5-VL-7B, Qwen3-VL-8B and Qwen3-VL-30B-A3B-Instruct.
