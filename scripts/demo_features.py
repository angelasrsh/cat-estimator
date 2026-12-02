"""Measure body + tail features on labeled cat photos and show them next to each other.

    python scripts/demo_features.py                      # every photo in data/my_cat
    python scripts/demo_features.py --dir data/labeled

The label is the mood word anywhere in the filename (subfolders included):
kirby_relaxed1.jpg, bovikPics/relaxed2_bovik.jpg -> 'relaxed'.
Prints a feature table and saves outputs/demo_features.png (mask + body/tail split per photo).
"""
import _path  # noqa: F401
from _show import grid, show
import argparse
import glob
import os

import cv2
import numpy as np

from catmood import config as C
from catmood.detect import CatDetector
from catmood.features import eye_features, shape_features, tail_features
from catmood.preprocess import denoise, enhance_contrast, resize
from catmood.segment import segment

COLS = ["height_norm", "leg_fill", "solidity", "arch", "tail_found", "tail_extension",
        "tail_angle_deg", "tail_len_ratio", "tail_width_ratio", "pupil_size"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/my_cat")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    paths = sorted(p for p in glob.glob(os.path.join(args.dir, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg", ".png")))
    det_model = CatDetector()
    rows, tiles = [], []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        label = C.canonical_mood(os.path.basename(os.path.dirname(p))) or C.label_from_filename(p) or "?"
        # Same preprocessing as CatMoodPipeline.run, so these numbers are exactly what classify() sees.
        dn = denoise(resize(cv2.imread(p)))
        img = enhance_contrast(dn)
        det = det_model.detect(img)
        mask = segment(img, det, "yolo+color")
        vis = {}
        eye = {}
        f = {**shape_features(mask), **tail_features(mask, dbg=vis), **eye_features(dn, mask, dbg=eye)}
        rows.append((name, label, f))

        tile = vis.get("tail_vis", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
        tile = cv2.resize(tile, (int(300 * tile.shape[1] / tile.shape[0]), 300))
        shown = img.copy()
        if eye.get("face_box"):                      # cyan = face box from ears, magenta = pupils
            fx1, fy1, fx2, fy2 = eye["face_box"]
            cv2.rectangle(shown, (fx1, fy1), (fx2, fy2), (255, 200, 0), 3)
            for b, t, _ in eye["ears"]:
                cv2.line(shown, tuple(map(int, b)), tuple(map(int, t)), (255, 0, 255), 4)
            for px, py, d in eye["pupils"]:
                cv2.circle(shown, (int(px), int(py)), max(3, int(d / 2)), (255, 0, 255), 3)
        photo = cv2.resize(shown, (tile.shape[1], 300))
        both = np.vstack([photo, tile])
        txt = f"{label}: ext {f.get('tail_extension', 0):.2f}  ang {f.get('tail_angle_deg', 0):+.0f}" \
            if f.get("tail_found") else f"{label}: tail not found"
        cv2.rectangle(both, (0, 0), (both.shape[1], 30), (30, 30, 30), -1)
        cv2.putText(both, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(both)

    print(f"\n{'photo':<16}{'label':<9}" + "".join(f"{c[:11]:>12}" for c in COLS))
    for name, label, f in rows:
        print(f"{name:<16}{label:<9}" + "".join(
            f"{f[c]:>12.2f}" if c in f else f"{'-':>12}" for c in COLS))
    # Per-mood medians: the numbers to pick classify() thresholds from.
    print(f"\nMEDIAN PER MOOD (n = photos; tail columns use only photos where a tail was found)")
    print(f"{'mood':<10}{'n':>3}" + "".join(f"{c[:11]:>12}" for c in COLS))
    for mood in [m for m in C.MOODS if any(l == m for _, l, _ in rows)]:
        fs = [f for _, l, f in rows if l == mood]
        cells = []
        for c in COLS:
            v = [f[c] for f in fs if c in f]
            cells.append(f"{np.median(v):>12.2f}" if v else f"{'-':>12}")
        print(f"{mood:<10}{len(fs):>3}" + "".join(cells))
    print("\nTile legend: gray = body, orange = tail piece, cyan = body hull, green = base, red = tip")

    # Tiles have different widths (photo aspect ratios); pad each to the widest so the grid lines up.
    tw = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, tw - t.shape[1]), (0, 0))) for t in tiles]
    fig = grid(tiles, per_row=2)

    os.makedirs("outputs", exist_ok=True)
    out = os.path.join("outputs", "demo_features.png")
    cv2.imwrite(out, fig)
    print(f"Saved figure -> {out}")
    if not args.no_show:
        show("Features (any key to close)", fig)


if __name__ == "__main__":
    main()
