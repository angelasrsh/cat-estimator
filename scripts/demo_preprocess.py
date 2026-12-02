"""Before/after pictures for the 3 preprocessing steps (video narration: resize -> denoise -> contrast).

Usage: python scripts/demo_preprocess.py                       (kirby_relaxed1, opens 4 windows)
       python scripts/demo_preprocess.py --image data/my_cat/kirby_scared.jpg --no-show
Saves PNGs to outputs/preprocess_steps/<photo name>/  (any key = next window)."""
import _path  # noqa: F401
from _show import show
import argparse, os
import cv2
import numpy as np
from catmood import config as C
from catmood.preprocess import resize, denoise, enhance_contrast
from catmood.segment import color_mask

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="data/my_cat/kirby_relaxed1.jpg")
ap.add_argument("--out", default="outputs/preprocess_steps")
ap.add_argument("--no-show", action="store_true")
a = ap.parse_args()

TILE_H = 420                                    # every panel is drawn at this height so they line up
name = os.path.splitext(os.path.basename(a.image))[0]
out = os.path.join(a.out, name)
os.makedirs(out, exist_ok=True)


def tile(img, title, note=""):
    """Scale a panel to TILE_H and add a title bar (and an optional note line) above it."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (int(img.shape[1] * TILE_H / img.shape[0]), TILE_H), interpolation=cv2.INTER_AREA)
    bar = np.full((70, img.shape[1], 3), (250, 235, 245), np.uint8)   # pastel header
    cv2.putText(bar, title, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 40, 90), 2, cv2.LINE_AA)
    if note:
        cv2.putText(bar, note, (10, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def row(*tiles):
    gap = np.full((tiles[0].shape[0], 12, 3), 255, np.uint8)
    parts = []
    for t in tiles:
        parts += [t, gap]
    return np.hstack(parts[:-1])


def page(title, *rows):
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 12), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    head = np.full((56, w, 3), 255, np.uint8)
    cv2.putText(head, title, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (90, 40, 90), 2, cv2.LINE_AA)
    return np.vstack([head] + rows)


def save_show(fname, img, title):
    path = os.path.join(out, fname)
    cv2.imwrite(path, img)
    print("saved", path)
    if not a.no_show:
        show(title, img)


def crop_box(img, frac=(0.35, 0.35, 0.25, 0.25)):
    """A zoom window (x, y, w, h as fractions) for close-ups of fur/edges."""
    h, w = img.shape[:2]
    x, y, cw, ch = int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h)
    return x, y, cw, ch


def zoom(img, box):
    x, y, w, h = box
    return cv2.resize(img[y:y + h, x:x + w], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)


def specks(mask):
    """Number of separate blobs and % of the image covered by the raw orange mask."""
    n, _ = cv2.connectedComponents(mask)
    return n - 1, 100 * cv2.countNonZero(mask) / mask.size


orig = cv2.imread(a.image)
if orig is None:
    raise SystemExit(f"could not read {a.image}")
small = resize(orig)                       # step 1
dn = denoise(small, "bilateral")           # step 2
gauss = denoise(small, "gaussian")
eq = enhance_contrast(dn, "clahe")         # step 3
glob_eq = enhance_contrast(dn, "hist_eq")

# ---------------- Step 1: resize ----------------
# Same 40-pixel "threshold" bar drawn on both: on the full photo it covers a tiny part of the tail.
RULER = 40
def with_ruler(img):
    img = img.copy()
    h, w = img.shape[:2]
    x0, y0 = int(0.05 * w), int(0.9 * h)
    th = max(2, w // 300)
    cv2.rectangle(img, (x0, y0 - RULER), (x0 + RULER, y0), (255, 0, 255), -1)
    cv2.putText(img, f"{RULER} px", (x0 + RULER + 8, y0), cv2.FONT_HERSHEY_SIMPLEX, w / 900, (255, 0, 255), th,
                cv2.LINE_AA)
    return img

oh, ow = orig.shape[:2]
sh, sw = small.shape[:2]
p1 = page("Step 1: Resize (longest side -> 960 px)",
          row(tile(with_ruler(orig), f"Before: {ow} x {oh}", "magenta = a 40-pixel square (tiny here)"),
              tile(with_ruler(small), f"After: {sw} x {sh}", f"same 40 px is {ow / sw:.1f}x bigger relative to the cat")))
save_show("1_resize.png", p1, "Step 1: Resize")

# ---------------- Step 2: denoise ----------------
box = crop_box(small)
x, y, w, h = box
mark = lambda im: cv2.rectangle(im.copy(), (x, y), (x + w, y + h), (0, 255, 255), 3)
raw_m, dn_m = color_mask(small), color_mask(dn)
(n_raw, pct_raw), (n_dn, pct_dn) = specks(raw_m), specks(dn_m)
p2 = page("Step 2: Denoise (bilateral, d=9, sigma 125)",
          row(tile(mark(small), "Before: resized photo", "yellow box = zoom below"),
              tile(mark(dn), "After: bilateral filter", "fur smoothed, outline kept")),
          row(tile(zoom(small, box), "Zoom: no denoise", "speckle noise in fur + floor"),
              tile(zoom(gauss, box), "Zoom: Gaussian blur", "noise gone but edges blur too"),
              tile(zoom(dn, box), "Zoom: bilateral", "noise gone, edges stay sharp")),
          row(tile(raw_m, "Orange mask WITHOUT denoise", f"{n_raw} separate blobs, {pct_raw:.1f}% of image"),
              tile(dn_m, "Orange mask WITH bilateral", f"{n_dn} separate blobs, {pct_dn:.1f}% of image")))
save_show("2_denoise.png", p2, "Step 2: Denoise")

# ---------------- Step 3: contrast ----------------
def hist(img_gray, color):
    """256-bin brightness histogram drawn as a small plot."""
    hgt, wid = 300, 512
    canvas = np.full((hgt, wid, 3), 255, np.uint8)
    hv = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).ravel()
    hv = hv / hv.max() * (hgt - 10)
    for i, v in enumerate(hv):
        cv2.line(canvas, (2 * i, hgt), (2 * i, hgt - int(v)), color, 2)
    return canvas

L = lambda im: cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2Lab))[0]
# Wrong way for comparison: equalize each B, G, R channel separately -> hues shift
bgr_eq = cv2.merge([cv2.equalizeHist(ch) for ch in cv2.split(dn)])
hue_shift = lambda im: float(np.mean(cv2.absdiff(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 0],
                                                 cv2.cvtColor(dn, cv2.COLOR_BGR2HSV)[..., 0])))
p3 = page("Step 3: Contrast (CLAHE on Lab lightness, clip 2.0, 8x8 tiles)",
          row(tile(dn, "Before: denoised", f"brightness std {L(dn).std():.0f}"),
              tile(glob_eq, "Global hist. equalization", f"std {L(glob_eq).std():.0f}: over-stretched"),
              tile(eq, "After: CLAHE", f"std {L(eq).std():.0f}: local detail, no blow-out")),
          row(tile(hist(L(dn), (150, 150, 150)), "Histogram: before", "brightness bunched up"),
              tile(hist(L(glob_eq), (60, 60, 200)), "Histogram: global", "spread to the extremes"),
              tile(hist(L(eq), (150, 60, 150)), "Histogram: CLAHE", "spread, but capped by clip limit")),
          row(tile(bgr_eq, "Equalize R, G, B separately", f"colors change (avg hue shift {hue_shift(bgr_eq):.1f})"),
              tile(eq, "Equalize Lab L only (ours)", f"colors kept (avg hue shift {hue_shift(eq):.1f})"),
              tile(color_mask(bgr_eq), "Orange mask after RGB eq.", f"{specks(color_mask(bgr_eq))[1]:.1f}% of image"),
              tile(color_mask(eq), "Orange mask after Lab-L CLAHE", f"{specks(color_mask(eq))[1]:.1f}% of image")))
save_show("3_contrast.png", p3, "Step 3: Contrast")

# ---------------- Overview ----------------
p0 = page("Preprocessing: resize -> denoise -> contrast",
          row(tile(orig, "Original", f"{ow} x {oh}"), tile(small, "1. Resize", f"{sw} x {sh}"),
              tile(dn, "2. Bilateral denoise"), tile(eq, "3. CLAHE on L")))
save_show("0_overview.png", p0, "Preprocessing overview")
