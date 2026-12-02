"""Live / video mood tracker: video on the left, mood panel on the right.
Source = camera index (iPhone via Camo/iVCam/Iriun) or a video file.

Usage: python scripts/live_tracker.py --source data/videos/kirby_relaxed1.mp4
       python scripts/live_tracker.py --source data/videos/kirby_scared1.mp4 --record outputs/kirby_scared1_tracked.mp4
       python scripts/live_tracker.py --source 1                        (phone camera)
Keys: q = quit, s = screenshot, p = pause

If the filename contains a mood (kirby_relaxed1.mp4), the panel shows that label and how often
the tracker agrees with it, and a summary is printed at the end (held-out video test)."""
import _path  # noqa: F401
from _show import screen_size
import argparse, os, sys, time
from collections import Counter, deque
import cv2
import numpy as np
from catmood import CatMoodPipeline
from catmood import config as C
from catmood.visualize import overlay, side_panel

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0")
ap.add_argument("--detect-every", type=int, default=C.DETECT_EVERY)
ap.add_argument("--record", default=None, help="save the tracker video (video + panel) here")
ap.add_argument("--no-show", action="store_true", help="process without a window (e.g. just --record)")
ap.add_argument("--log", default=None, help="write per-frame CSV (frame, mood, confidence, cat_found) here")
ap.add_argument("--start", type=float, default=0, help="start at this second of the video")
ap.add_argument("--seconds", type=float, default=0, help="only process this many seconds (0 = to the end)")
a = ap.parse_args()
C.DETECT_EVERY = a.detect_every

src = int(a.source) if a.source.isdigit() else a.source
# CAP_DSHOW opens virtual webcams (Camo/iVCam) faster and more reliably on Windows
cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and sys.platform == "win32" else cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Could not open source {a.source}. Try --source 0/1/2 or a video path "
             f"(iPhone HEVC .MOV may need converting to H.264 .mp4).")
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
if a.start and isinstance(src, str):
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
max_frames = int(a.seconds * src_fps) if a.seconds else None
truth = C.label_from_filename(a.source) if isinstance(src, str) else None

pipe = CatMoodPipeline(live=True)
logf = open(a.log, "w") if a.log else None
if logf:
    logf.write("frame,mood,confidence,cat_found\n")
history, counts = deque(maxlen=90), Counter()
writer, fps, paused, shot, n, n_agree, win = None, 0.0, False, 0, 0, 0, None
os.makedirs("outputs", exist_ok=True)
while True:
    if not paused:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        t = time.perf_counter()
        r = pipe.run(frame)
        fps = 0.9 * fps + 0.1 * (1 / max(time.perf_counter() - t, 1e-6))  # smoothed FPS (log it for the paper!)
        mood = C.canonical_mood(r["mood"]) or "unknown"
        if logf:
            logf.write(f"{n},{mood},{float(r['confidence']):.3f},{int(r.get('det') is not None)}\n")
        history.append(mood); counts[mood] += 1; n += 1
        n_agree += truth is not None and mood == truth
        left = overlay(r["image"], {**r, "reasons": []}, fps)        # reasons go in the side panel instead
        vis = np.hstack([left, side_panel(r, left.shape[0], list(history), truth, n_agree / n if truth else None)])
        if a.record:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(vis)
    if not a.no_show:
        title = "Cat Mood Tracker (q quit, s screenshot, p pause)"
        if win is None:                                               # fit the window to the screen once
            sw, sh = screen_size(); s = min(0.9 * sw / vis.shape[1], 0.85 * sh / vis.shape[0], 1.0)
            cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(title, int(vis.shape[1] * s), int(vis.shape[0] * s)); win = title
        cv2.imshow(title, vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("p"):
            paused = not paused
        if k == ord("s"):
            shot += 1; cv2.imwrite(f"outputs/live_shot_{shot:02d}.png", vis); print("saved screenshot")

print(f"\nframes: {n}   final smoothed FPS: {fps:.1f} (detect every {a.detect_every})")
if n:
    print("mood share: " + ", ".join(f"{m} {c / n:.0%}" for m, c in counts.most_common()))
if truth and n:
    print(f"label from filename: {truth}   frames agreeing: {n_agree}/{n} = {n_agree / n:.0%}")
if truth and n:
    known = n - counts["unknown"]
    if known:
        print(f"frames with a cat: {known}/{n}   agreeing among those: {n_agree}/{known} = {n_agree / known:.0%}")
cap.release()
if writer: writer.release()
if logf: logf.close()
cv2.destroyAllWindows()
