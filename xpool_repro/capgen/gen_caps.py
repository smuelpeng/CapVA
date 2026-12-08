"""Generate MSR-VTT-style short search captions for a video list (Qwen3-VL, picture only,
optionally with a Whisper transcript of the clip's own audio).

The prompt asks for one sentence per line in the style of MSR-VTT queries and explicitly
requests the facets that query analysis showed are missing from the current captions:
who (gender/age), how many, whether anyone speaks or sings, what kind of footage it is,
and the dominant colors. Output: one JSONL row per video with a 'captions' list.
usage: python gen_caps.py --videos DIR --video-list JSON --model PATH --out FILE [--asr DIR]
"""
import argparse, hashlib, json, os, re, time
from pathlib import Path
import numpy as np, torch

HEAD = ("Watch this short video clip and write {n} independent one-sentence English search "
        "captions for it, in the style of someone typing a query to find this exact clip.\n")
BODY = ("Cover these points across the lines, only when the clip shows them:\n"
        "- who appears: say man, woman, girl, boy, people, and how many (one, two, a group)\n"
        "- what they do, including any distinctive movement or change over time\n"
        "- whether anyone is talking, singing, playing music or dancing\n"
        "- what kind of footage it is: cartoon or animation, video game, movie or TV scene, "
        "news, interview, tutorial, commercial, sports, home video\n"
        "- the main objects, the setting, the dominant colors, and any legible on-screen words\n"
        "Rules: 6 to 16 words per line, simple present tense, plain concrete wording, no names "
        "of real people, no guessing what is not visible. One caption per line, no numbering, "
        "no labels, no extra text.")
# v2: v1 over-claimed speech/music (precision 47% / 23% on dev200) and looped on 26 videos.
# Footage type is stated once, first; sound-related words only from visible evidence;
# every line must add a new detail.
BODY_V2 = ("Line 1 must say what kind of footage this is, in a few plain words (for example: a cartoon, "
           "a video game, a movie scene, a TV show, a news report, a music video, a sports game, "
           "a cooking tutorial, a home video, a commercial).\n"
           "The other lines describe the clip, each adding a detail the previous lines did not mention:\n"
           "- who appears: man, woman, girl, boy, people, and how many (one, two, a group)\n"
           "- what they do, including any distinctive movement or change over time\n"
           "- the main objects, the setting, the dominant colors, and any legible on-screen words\n"
           "- say someone is talking, singing or playing music only when the frames clearly show it "
           "(a person facing the camera or a microphone with mouth open, an instrument being played, "
           "a performer on a stage); otherwise do not mention sound at all\n"
           "Rules: 6 to 16 words per line, simple present tense, plain concrete wording, no names "
           "of real people, nothing that is not visible. Never repeat a caption or a near copy of one. "
           "One caption per line, no numbering, no labels, no extra text.")
ASR = ("\nA speech-to-text transcript of this clip's audio follows. Use it only to tell whether "
       "someone is talking or singing and what the clip is about; never quote it verbatim and "
       "never treat it as visible text.\nTranscript: {t}\n")


def parse(text, n):
    out = []
    for line in text.splitlines():
        s = re.sub(r"^\s*(?:[-*•]|(?:line\s*)?\d+[.:)])\s*", "", line, flags=re.I).strip()
        s = s.strip('"').strip()
        if len(s.split()) >= 4 and s not in out:
            out.append(s)
    return out[:n]


def frames(path, k):
    """k evenly spaced RGB frames at 224x224 via cv2 (the pod image has no decord)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    ix = np.rint(np.linspace(0, n - 1, k)).astype(int).tolist()
    out = []
    for i in ix:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        for _ in range(5):
            if ok:
                break
            ok, f = cap.read()
        if not ok:
            assert out, path
            f = out[-1]
        else:
            f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        out.append(f)
    cap.release()
    return np.stack(out), n, fps, ix


def main():
    p = argparse.ArgumentParser()
    for s in ("videos", "video-list", "out"):
        p.add_argument("--" + s, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--asr", help="dir with <video_id>.txt transcripts; enables the ASR prompt")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-new", type=int, default=400)
    p.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    p.add_argument("--rep-penalty", type=float, default=1.0)
    p.add_argument("--english", action="store_true", help="repair pass: insist on English output")
    a = p.parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers.video_utils import VideoMetadata
    vids = json.load(open(a.video_list))
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    # load straight onto the GPU: several 30B processes in one pod must not stage weights in CPU RAM
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    prompt_text = HEAD.format(n=a.n) + (BODY if a.prompt == "v1" else BODY_V2)
    if a.english:  # a few clips (e.g. wildlife documentaries with Chinese watermarks) got Chinese replies
        prompt_text += " Write every caption in English only, even if the clip shows text in another language."
    sha = hashlib.sha256((prompt_text + ("|asr" if a.asr else "")).encode()).hexdigest()
    t0 = time.monotonic()
    # resume: keep complete rows already written, skip their videos, append the rest
    done, keep = set(), []
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a row cut off by a crash
            if r.get("prompt_sha256") == sha and r["video_id"] not in done:
                done.add(r["video_id"]); keep.append(line if line.endswith("\n") else line + "\n")
        with open(a.out, "w") as fh:
            fh.writelines(keep)
    vids = [v for v in vids if v not in done]
    print(json.dumps(dict(resumed=len(done), todo=len(vids))), flush=True)
    with open(a.out, "a") as fh:
        for off in range(0, len(vids), a.batch):
            chunk = vids[off:off + a.batch]
            vids_px, metas, texts = [], [], []
            for v in chunk:
                px, n, fps, ix = frames(Path(a.videos) / (v + ".mp4"), a.frames)
                vids_px.append(px)
                metas.append(VideoMetadata(total_num_frames=n, fps=fps, frames_indices=ix))
                body = prompt_text
                if a.asr:
                    f = Path(a.asr) / (v + ".txt")
                    tr = f.read_text().strip() if f.exists() else ""
                    body += ASR.format(t=tr[:600]) if tr else "\nThis clip has no speech in its audio.\n"
                texts.append(proc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": body}]}],
                    tokenize=False, add_generation_prompt=True))
            inp = proc(text=texts, videos=vids_px, video_metadata=metas, do_sample_frames=False,
                       padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False,
                                     repetition_penalty=a.rep_penalty)
            for v, reply in zip(chunk, proc.batch_decode(out[:, inp.input_ids.size(1):], skip_special_tokens=True)):
                caps = parse(reply, a.n)
                fh.write(json.dumps(dict(video_id=v, captions=caps, raw=reply, model=a.model,
                                         prompt_sha256=sha, prompt=a.prompt, asr=bool(a.asr)), ensure_ascii=False) + "\n")
            fh.flush()
            print(json.dumps(dict(done=off + len(chunk), total=len(vids), s=round(time.monotonic() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
