"""Copy a small, balanced sample of ORANGE cats from Roboflow into data/labeled/<mood>/.

    python scripts/sample_roboflow.py                 # ~50 images total
    python scripts/sample_roboflow.py --total 80 --min-orange 0.3
    python scripts/sample_roboflow.py --non-orange --total 10    # other cats -> data/labeled_other/

Why orange only: our color mask is tuned to an orange tabby, so gray/black cats would fail
segmentation and say nothing about the mood rules. A cat counts as orange if enough of its
YOLO mask falls inside config.HSV_LOW..HSV_HIGH.
Roboflow folder names are mapped with config.canonical_mood (attentive -> alert, ...).
After it runs: open data/labeled/ and DELETE any image whose label you disagree with
(the Roboflow labels are noisy). What is left is your curated test set.
"""
import _path  # noqa: F401
import argparse
import glob
import os
import random
import shutil
from collections import defaultdict

import cv2
import numpy as np

from catmood import config as C
from catmood.detect import CatDetector


# Stricter than the segmentation range: the mask range (S>=43) also accepts brown/tan tabbies,
# which are not the cat this system is tuned for. Strong saturation + brightness = ginger fur.
ORANGE_LOW = (C.HSV_LOW[0], 110, 110)


def orange_fraction(img, det):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    fur = cv2.inRange(hsv, np.array(ORANGE_LOW, np.uint8), np.array(C.HSV_HIGH, np.uint8))
    m = det["mask"] > 0
    return float((fur[m] > 0).mean()) if m.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/roboflow/train")
    ap.add_argument("--dst", default="data/labeled")
    ap.add_argument("--total", type=int, default=50)
    ap.add_argument("--min-orange", type=float, default=0.4, help="fraction of cat pixels that must be orange")
    ap.add_argument("--non-orange", action="store_true",
                    help="pick NON-orange cats instead (orange fraction < 0.05), for the generalization test")
    args = ap.parse_args()
    if args.non_orange and args.dst == "data/labeled":
        args.dst = "data/labeled_other"   # keep them apart so orange vs other accuracy can be compared

    pools = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(args.src, "*"))):
        mood = C.canonical_mood(os.path.basename(d)) if os.path.isdir(d) else None
        if mood:
            pools[mood] += glob.glob(os.path.join(d, "*.jpg"))
    # Equal share per mood; small moods (annoyed) give their leftover share to the others.
    quota, left = {}, args.total
    for m in sorted(pools, key=lambda m: len(pools[m])):
        quota[m] = min(len(pools[m]), left // (len(pools) - len(quota)))
        left -= quota[m]

    random.seed(0)
    det_model = CatDetector()
    for mood, files in pools.items():
        random.shuffle(files)
        os.makedirs(os.path.join(args.dst, mood), exist_ok=True)
        got = checked = 0
        for f in files:
            if got >= quota[mood]:
                break
            checked += 1
            img = cv2.imread(f)
            det = det_model.detect(img) if img is not None else None
            if det is None:
                continue
            frac = orange_fraction(img, det)
            if (frac >= 0.05) if args.non_orange else (frac < args.min_orange):
                continue
            x1, y1, x2, y2 = det["box"]
            if (x2 - x1) * (y2 - y1) > 0.8 * img.shape[0] * img.shape[1]:
                continue   # cat fills the frame: usually a face close-up, no body/tail to measure
            shutil.copy(f, os.path.join(args.dst, mood, "rf_" + os.path.basename(f).split("_png")[0] + ".jpg"))
            got += 1
        print(f"{mood:<8} copied {got:>3} / quota {quota[mood]:>3}  (checked {checked} of {len(files)})")
    print(f"\nNow review {args.dst}/<mood>/ and delete images whose label looks wrong, then run:\n"
          f"  python scripts/eval_mood.py {args.dst}")


if __name__ == "__main__":
    main()
