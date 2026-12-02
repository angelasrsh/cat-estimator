"""Cut the best N-second window out of each tracked video (for the presentation video).

    python scripts/make_clips.py outputs/tracked_v2 outputs/tracked_clips --seconds 5

For every <name>_tracked.mp4 with a matching <name>.csv (written by live_tracker.py --log), picks the
window where a cat is detected in the most frames (ties -> higher mean confidence) and copies those
frames, overlay and side panel included, into <out>/<name>_clip.mp4. No re-processing needed.
"""
import argparse, csv, glob, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for vid in sorted(glob.glob(os.path.join(a.src, "*_tracked.mp4"))):
    base = os.path.basename(vid)[:-len("_tracked.mp4")]
    log = os.path.join(a.src, base + ".csv")
    if not os.path.exists(log):
        print(f"skip {base}: no log"); continue
    rows = list(csv.DictReader(open(log)))
    found = np.array([int(r["cat_found"]) for r in rows]); conf = np.array([float(r["confidence"]) for r in rows])
    cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    win = min(len(rows), int(a.seconds * fps))
    score = np.convolve(found + 0.01 * conf, np.ones(win), "valid")       # cat frames first, confidence breaks ties
    start = int(score.argmax())
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(os.path.join(a.out, base + "_clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(win):
        ok, f = cap.read()
        if not ok: break
        out.write(f)
    out.release()
    moods = [r["mood"] for r in rows[start:start + win]]
    top = max(set(moods), key=moods.count)
    print(f"{base:<32} clip {start / fps:5.1f}s-{(start + win) / fps:5.1f}s  cat in {found[start:start + win].mean():.0%} of frames  mostly {top}")
