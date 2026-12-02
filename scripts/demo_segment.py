"""Step-by-step demo of the cat mask, for video footage.

    python scripts/demo_segment.py                                   # synthetic test scene
    python scripts/demo_segment.py --image "data/my_cat/kirby.jpg"   # your photo, color only
    python scripts/demo_segment.py --image "data/my_cat/kirby.jpg" --yolo   # + YOLO outline helper
    python scripts/demo_segment.py --image ... --box 120 80 520 400  # manual box crop instead

Prints each stage's pixel count, shows a labeled 2x4 panel window (any key closes),
and saves it to outputs/demo_segment_<name>.png.
"""
import _path  # noqa: F401  (lets us import catmood)
from _show import show
import argparse
import os
import time

import cv2
import numpy as np

from catmood import config as C
from catmood.preprocess import denoise
from catmood.segment import apply_helper, color_mask, refine_mask

ORANGE = (30, 120, 235)   # BGR orange fur
CREAM = (200, 225, 240)   # pale belly: fails the orange threshold -> hole
DARK = (20, 50, 110)      # dark tail rings
FLOOR = (60, 60, 60)


def synthetic_cat():
    """A simple test scene with the cat's known problem areas built in."""
    img = np.full((360, 520, 3), FLOOR, np.uint8)
    cv2.ellipse(img, (250, 200), (120, 60), 0, 0, 360, ORANGE, -1)          # body
    cv2.circle(img, (130, 150), 45, ORANGE, -1)                              # head
    for x in (170, 210, 290, 330):                                           # legs
        cv2.rectangle(img, (x, 240), (x + 18, 300), ORANGE, -1)
    cv2.ellipse(img, (250, 215), (55, 22), 0, 0, 360, CREAM, -1)             # cream belly (hole)
    cv2.line(img, (365, 190), (460, 90), ORANGE, 22)                         # bushy tail
    for t in (0.25, 0.5, 0.75):                                              # dark rings
        cx, cy = int(365 + t * 95), int(190 - t * 100)
        cv2.circle(img, (cx, cy), 9, DARK, -1)
    for p in [(40, 330), (480, 320), (60, 40), (490, 30)]:                   # orange specks (noise)
        cv2.circle(img, p, 5, ORANGE, -1)
    cv2.rectangle(img, (20, 300), (70, 345), ORANGE, -1)                     # orange "couch" blob
    noise = np.random.default_rng(0).normal(0, 6, img.shape)                 # sensor noise
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def label(panel, text, sub=""):
    """Turn a mask or image into a BGR panel with a title bar."""
    if panel.ndim == 2:
        panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    bar = np.full((44, panel.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 200, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="photo to segment (default: synthetic test scene)")
    ap.add_argument("--yolo", action="store_true", help="use YOLO's coarse outline as a helper mask")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="manual box crop")
    ap.add_argument("--denoise", default=C.DENOISE, choices=["bilateral", "gaussian", "median", "none"],
                    help="preprocess filter before the color mask (try 'none' to see why it matters)")
    ap.add_argument("--max-side", type=int, default=420, help="resize so panels fit on screen")
    ap.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = ap.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"could not read {args.image} (check the path; put it in quotes if it has spaces)")
        s = min(1.0, args.max_side / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        box = [v * s for v in args.box] if args.box else None
        name = os.path.splitext(os.path.basename(args.image))[0]
    else:
        img, box, name = synthetic_cat(), None, "synthetic"

    helper = None
    if args.yolo:
        from catmood.detect import CatDetector
        det = CatDetector().detect(img)
        if det is None or not det["mask"].any():
            print("YOLO found no cat; continuing without the helper.")
        else:
            helper = det["mask"]
            print(f"YOLO cat conf={det['conf']:.2f}  box={det['box']}")

    total = img.shape[0] * img.shape[1]
    pct = lambda m: f"{cv2.countNonZero(m):>7,} px  ({100 * cv2.countNonZero(m) / total:5.1f}% of image)"

    print(f"\n=== Cat mask demo: {name}  ({img.shape[1]}x{img.shape[0]}) ===")
    print(f"Denoise    {args.denoise}")
    print(f"HSV range  low={C.HSV_LOW}  high={C.HSV_HIGH}")
    print(f"Kernels    close={C.CLOSE_KERNEL}  open={C.OPEN_KERNEL}  helper grow={C.HELPER_GROW}px")
    if box:
        print(f"Box        {tuple(round(v) for v in box)}")
    print()

    t0 = time.perf_counter()
    img = denoise(img, args.denoise)
    raw = color_mask(img, box)
    if helper is not None:
        helped, grown = apply_helper(raw, helper)
        helper_sub = "color AND grown YOLO outline"
    else:
        helped, grown = raw, None
        helper_sub = "skipped (run with --yolo)"
    steps = {}
    final = refine_mask(helped, steps=steps)
    ms = (time.perf_counter() - t0) * 1000

    rows = [
        ("1. HSV color mask", raw, "inRange on hue/sat/val"),
        ("2. YOLO helper", helped, helper_sub),
        ("3. Closing", steps["closed"], "joins small gaps"),
        ("4. Hole fill", steps["filled"], "fills cream belly"),
        ("5. Opening", steps["opened"], f"smooths edges -> {steps['n_components']} blobs"),
        ("6. Largest component", final, "drops specks, keeps the cat"),
    ]
    for title, m, why in rows:
        print(f"  {title:<22} {pct(m)}   {why}")
    print(f"\n  Total time: {ms:.1f} ms\n")

    # Input panel: show the YOLO outline (grown) in cyan and any manual box.
    shown = img.copy()
    if grown is not None:
        cs, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown, cs, -1, (255, 255, 0), 2)
    if box:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(shown, (x1, y1), (x2, y2), (255, 200, 0), 2)

    # Final panel: green tint + outline, reads well on video.
    overlay = img.copy()
    overlay[final > 0] = (0.5 * overlay[final > 0] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    cs, _ = cv2.findContours(final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cs, -1, (0, 255, 0), 2)

    in_sub = f"{name}, {args.denoise}" + (", cyan = grown YOLO outline" if grown is not None else "")
    p = [label(shown, "0. Input", in_sub)] + [label(m, t, w) for t, m, w in rows]
    p.append(label(overlay, "7. Final mask on image", f"{cv2.countNonZero(final):,} px"))
    grid = np.vstack([np.hstack(p[:4]), np.hstack(p[4:])])

    os.makedirs("outputs", exist_ok=True)
    tag = "yolo" if helper is not None else ("box" if box else "color")
    out = os.path.join("outputs", f"demo_segment_{name}_{tag}_{args.denoise}.png")
    cv2.imwrite(out, grid)
    print(f"Saved figure -> {out}")

    if not args.no_show:
        show("Cat mask demo (any key to close)", grid)


if __name__ == "__main__":
    main()
