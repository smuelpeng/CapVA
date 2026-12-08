# MSR-VTT captions

The 34 texts per video behind the 51.07 result, for all 10,000 MSR-VTT videos (9K train and
1K-A test). Each file is gzipped JSON Lines with one video per row, keyed by `video_id`
(`video0` … `video9999`). Prompts only see the video frames, never the MSR-VTT annotations.

| file | model | texts per video | total |
|---|---|---:|---:|
| `msrvtt.paper.s3.jsonl.gz` | structured fields, CapVA §3.2 schema (S=3 segments) | 11 + 3 | 140,000 |
| `msrvtt.qwen25.search.jsonl.gz` | Qwen2.5-VL-7B-Instruct, short retrieval-style | 1–4 | 39,987 |
| `msrvtt.qwen3.temporal.jsonl.gz` | Qwen3-VL-8B-Instruct, short, 8 time points | 4 | 40,000 |
| `msrvtt.qwen3-30b.v2.jsonl.gz` | Qwen3-VL-30B-A3B-Instruct, prompt v2, 8 frames | 6–12 | 119,552 |

## Formats

`msrvtt.paper.s3` rows have `overall` (whole-video fields) and `segments` (3 per video, each
with `start_time`, `end_time`, `frame_indices` and `fields`). The 11 whole-video fields used are
`scene_summary`, `characters_summary`, `objects_summary`, `event_summary`, `actions_summary`,
`text_summary`, `emotions_summary`, `sensory_audio_summary`, `presentation_style_summary`,
`narrative_summary`, `overall_summary`; each segment contributes its `fields.summary`.
An empty field falls back to `overall_summary`.

The other three files have a `captions` list per row. `msrvtt.qwen3-30b.v2` also keeps the raw
model output, the prompt and its SHA-256. Videos whose first pass gave fewer than 6 captions or
any Chinese text were regenerated with an English-only instruction (`repaired: true`). One
video, `video3920` (a wildlife clip with Chinese subtitles), still answered in Chinese and uses
the English captions of the two smaller Qwen models instead (`fallback: "qwen_old"`).

## Slot order

[capva/captions.py](../capva/captions.py) concatenates the files in this order and pads
videos with fewer than 34 texts by cycling their own list:

```
0–10   paper whole-video fields (slot 10 = overall_summary)
11–13  paper segment summaries, in time order
14–17  Qwen2.5-VL-7B
18–21  Qwen3-VL-8B
22–33  Qwen3-VL-30B v2
```

```python
import gzip, json
for line in gzip.open("captions/msrvtt.qwen3-30b.v2.jsonl.gz", "rt"):
    row = json.loads(line)
    print(row["video_id"], row["captions"][:2])
    break
```
