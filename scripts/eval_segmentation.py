"""Segmentation benchmark vs. Oxford-IIIT Pet trimaps -> Table I of the paper.
Trimap values: 1 = pet, 2 = background, 3 = border (border pixels are ignored in scoring).
Usage: python scripts/eval_segmentation.py --method all --limit 200
       python scripts/eval_segmentation.py --method color+morph --denoise gaussian --contrast none   (ablation)"""
import _path  # noqa: F401
import argparse, csv, glob, os, time
import cv2
import numpy as np
from catmood import config as C
from catmood import preprocess as P
from catmood.detect import CatDetector
from catmood.segment import segment

METHODS = ["yolo", "color", "color+morph", "grabcut"]
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/oxford")
ap.add_argument("--method", default="all")
ap.add_argument("--limit", type=int, default=200)
ap.add_argument("--breeds", default="", help="comma list, e.g. 'Abyssinian,Maine_Coon' (orange-ish breeds)")
ap.add_argument("--denoise", default=C.DENOISE); ap.add_argument("--contrast", default=C.CONTRAST)
a = ap.parse_args()


def iou_dice(pred, gt, valid):
    p, g = (pred > 0) & valid, gt & valid
    inter, union = (p & g).sum(), (p | g).sum()
    return inter / max(union, 1), 2 * inter / max(p.sum() + g.sum(), 1)


files = sorted(f for f in glob.glob(os.path.join(a.root, "images", "*.jpg")) if os.path.basename(f)[0].isupper())
if a.breeds:
    keep = tuple(a.breeds.split(","))
    files = [f for f in files if os.path.basename(f).startswith(keep)]
files = files[: a.limit]
methods = METHODS if a.method == "all" else [a.method]
det_model = CatDetector()
scores = {m: [] for m in methods}
for f in files:
    tri = cv2.imread(os.path.join(a.root, "annotations", "trimaps", os.path.basename(f)[:-4] + ".png"), 0)
    img = cv2.imread(f)
    if tri is None or img is None:
        continue
    x = P.resize(img)
    try: x = P.denoise(x, a.denoise)
    except NotImplementedError: pass
    try: x = P.enhance_contrast(x, a.contrast)
    except NotImplementedError: pass
    tri = cv2.resize(tri, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_NEAREST)
    gt, valid = tri == 1, tri != 3
    det = det_model.detect(x)
    for m in list(methods):
        t = time.perf_counter()
        try:
            pred = segment(x, det, m)
        except NotImplementedError as e:
            print(f"[{m}] not implemented yet ({e})"); methods.remove(m); continue
        ms = (time.perf_counter() - t) * 1000
        scores[m].append((*iou_dice(pred, gt, valid), ms))

os.makedirs("outputs", exist_ok=True)
out = "outputs/seg_results.csv"
with open(out, "a", newline="") as fh:
    w = csv.writer(fh)
    print(f"\n{len(files)} cat images | denoise={a.denoise} contrast={a.contrast}")
    print(f"{'method':<14}{'IoU':>8}{'Dice':>8}{'ms':>8}")
    for m, s in scores.items():
        if not s: continue
        s = np.array(s)
        print(f"{m:<14}{s[:,0].mean():>8.3f}{s[:,1].mean():>8.3f}{s[:,2].mean():>8.1f}")
        w.writerow([m, a.denoise, a.contrast, len(s), *s.mean(0).round(4)])
print(f"appended to {out}")
