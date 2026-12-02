"""Save every Nth frame of a video as a JPG (turn today's videos into test photos).
Usage: python scripts/extract_frames.py data/videos/loaf.mp4 --every 15"""
import argparse, os
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--every", type=int, default=15)
ap.add_argument("--out", default="data/my_cat/frames")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cap, i, n = cv2.VideoCapture(a.video), 0, 0
stem = os.path.splitext(os.path.basename(a.video))[0]
while True:
    ok, f = cap.read()
    if not ok: break
    if i % a.every == 0:
        cv2.imwrite(os.path.join(a.out, f"{stem}_{i:05d}.jpg"), f); n += 1
    i += 1
print(f"saved {n} frames to {a.out}")
