"""Decode X-Pool's 'uniform' frames once (decord) and cache them as uint8 .npy.

X-Pool's MSR-VTT loader uses video_sample_type='uniform' for train and test, so the
12 frame indices per video are fixed: midpoints of 12 equal bins over
cv2.CAP_PROP_FRAME_COUNT. Every video is also decoded with upstream cv2 logic and
must match decord byte-for-byte, otherwise the cv2 frames are stored and the
mismatch is recorded.
usage: python -I build_frame_cache.py VIDEO_DIR OUT_DIR [--workers N] [--num-frames 12]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

def bins(vlen, n):
    k = min(n, vlen)
    iv = np.linspace(start=0, stop=vlen, num=k + 1).astype(int)
    return [int((iv[i] + iv[i + 1] - 1) // 2) for i in range(k)]

def cv2_frames(path, idxs):
    import cv2
    cap = cv2.VideoCapture(path); out = []
    for index in idxs:  # same retry logic as datasets/video_capture.py
        cap.set(cv2.CAP_PROP_POS_FRAMES, index); ret, frame = cap.read()
        if not ret:
            for _ in range(5):
                ret, frame = cap.read()
                if ret: break
        if not ret: raise ValueError(f"cv2 read failed {path} @ {index}")
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release(); return np.stack(out)

def work(job):
    vid, src, dst, n = job
    import cv2, decord
    cap = cv2.VideoCapture(src); assert cap.isOpened(), src
    vlen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    idxs = bins(vlen, n)
    ref = cv2_frames(src, idxs)
    try:
        dec = decord.VideoReader(src, num_threads=1).get_batch(idxs).asnumpy()
        same = dec.shape == ref.shape and np.array_equal(dec, ref)
    except Exception:
        same = False
    frames = ref
    if len(frames) < n:  # upstream pads by repeating the last frame
        frames = np.concatenate([frames, np.repeat(frames[-1:], n - len(frames), 0)])
    tmp = dst + ".tmp.npy"; np.save(tmp, np.ascontiguousarray(frames)); os.replace(tmp, dst)
    st = os.stat(src)
    return dict(video_id=vid, vlen=vlen, idxs=idxs, shape=list(frames.shape),
                decord_equal=bool(same), src_size=st.st_size, src_mtime=st.st_mtime)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("videos"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=48); ap.add_argument("--num-frames", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    vids = sorted(f[:-4] for f in os.listdir(a.videos) if f.endswith(".mp4"))
    jobs = [(v, os.path.join(a.videos, v + ".mp4"), os.path.join(a.out, v + ".npy"), a.num_frames) for v in vids]
    t = time.time(); recs = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs, chunksize=8)):
            recs.append(r)
            if (i + 1) % 1000 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
    recs.sort(key=lambda r: int(r["video_id"][5:]))
    summary = dict(videos=len(recs), num_frames=a.num_frames, sample="uniform (upstream bin midpoints)",
                   source_dir=os.path.abspath(a.videos), stored_from="cv2 (upstream decoder)",
                   decord_equal=sum(r["decord_equal"] for r in recs),
                   short_videos=sum(r["vlen"] < a.num_frames for r in recs), seconds=round(time.time() - t, 1))
    json.dump(dict(summary=summary, videos=recs), open(os.path.join(a.out, "index.json"), "w"))
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
