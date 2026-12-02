"""Run the pipeline on one photo (or a folder). Saves overlay + optional stage-by-stage debug grid.
Usage: python scripts/run_photo.py data/my_cat/loaf.jpg --debug"""
import _path  # noqa: F401
import argparse, glob, os
import cv2
from catmood import CatMoodPipeline
from catmood.debug import DebugSaver
from catmood.visualize import overlay

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--debug", action="store_true", help="save every stage to outputs/debug/<name>/")
ap.add_argument("--out", default="outputs/results")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.path, "*.*"))) if os.path.isdir(a.path) else [a.path]
pipe = CatMoodPipeline(live=False)
os.makedirs(a.out, exist_ok=True)
for f in files:
    img = cv2.imread(f)
    if img is None:
        continue
    name = os.path.splitext(os.path.basename(f))[0]
    dbg = DebugSaver(f"outputs/debug/{name}", enabled=a.debug)
    r = pipe.run(img, dbg)
    vis = overlay(r["image"], r)
    dbg.save("final", vis); dbg.save_grid()
    cv2.imwrite(os.path.join(a.out, name + "_mood.jpg"), vis)
    print(f"{name}: {r['mood']} ({r['confidence']:.0%}) {r['ms']:.0f} ms  skipped={r['skipped']}")
