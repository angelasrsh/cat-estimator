"""Mood accuracy on labeled images -> Table III + confusion matrix.

Accepts either layout; labels are normalized with config.canonical_mood (so Roboflow's
'attentive' -> alert, 'uncomfortable' -> scared, 'friendly' -> relaxed, ...; 'sad' etc. skipped):
  folders:   <root>/<label>/*.jpg        e.g. data/labeled/relaxed/, data/roboflow/train/attentive/
  filenames: mood word anywhere in the name, any subfolder depth
             e.g. data/my_cat/kirby_relaxed1.jpg, data/my_cat/bovikPics/relaxed2_bovik.jpg

Usage: python scripts/eval_mood.py data/labeled
       python scripts/eval_mood.py data/my_cat
       python scripts/eval_mood.py data/roboflow/train --per-class 30     (balanced sample, faster)
       python scripts/eval_mood.py data/labeled --knn                     (+ kNN/SVM, 5-fold CV)"""
import _path  # noqa: F401
import argparse, glob, os, random
from collections import Counter
import cv2
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from catmood import CatMoodPipeline
from catmood import config as C

IMG_EXT = (".jpg", ".jpeg", ".png")

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--knn", action="store_true")
ap.add_argument("--per-class", type=int, default=0, help="random sample N images per label (0 = all)")
a = ap.parse_args()


def collect(root, folder_mood=None):
    """Return [(path, canonical_label)]. A folder named after a mood labels everything inside it;
    any other folder (e.g. my_cat/bovikPics) is searched and its files labeled by filename."""
    items, skipped = [], Counter()
    for entry in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(entry):
            name = os.path.basename(entry)
            if name.lower() in C.LABEL_ALIASES and C.canonical_mood(name) is None:
                skipped[name] += len(os.listdir(entry))           # e.g. roboflow 'sad'
                continue
            sub, sk = collect(entry, C.canonical_mood(name) or folder_mood)
            items += sub; skipped += sk
        elif entry.lower().endswith(IMG_EXT):
            mood = folder_mood or C.label_from_filename(entry)
            if mood is None:
                skipped[os.path.basename(entry)] += 1
            else:
                items.append((entry, mood))
    return items, skipped


items, skipped = collect(a.root)
if a.per_class:
    random.seed(0)
    by = {}
    for f, m in items: by.setdefault(m, []).append((f, m))
    items = [x for m in sorted(by) for x in random.sample(by[m], min(a.per_class, len(by[m])))]
print("labels used:", dict(Counter(m for _, m in items)))
if skipped: print("skipped (no mapping in config.LABEL_ALIASES):", dict(skipped))

pipe = CatMoodPipeline(live=False)
y_true, y_pred, feats = [], [], []
for f, label in items:
    img = cv2.imread(f)
    if img is None: continue
    r = pipe.run(img)
    y_true.append(label)
    y_pred.append(C.canonical_mood(r["mood"]) or "unknown")    # friendly -> relaxed on both sides
    feats.append(r.get("features", {}))

print(f"{len(y_true)} images | rule-based accuracy: {accuracy_score(y_true, y_pred):.3f}")
os.makedirs("outputs", exist_ok=True)
order = [m for m in C.MOODS if m in set(y_true) | set(y_pred)]
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=order, xticks_rotation=45, cmap="Blues")
plt.title("Rule-based mood classifier"); plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150)
print("saved outputs/confusion_matrix.png")

if a.knn:
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keys = sorted({k for f in feats for k in f})
    if not keys:
        raise SystemExit("No features yet: implement shape_features/tail_features first.")
    X = np.array([[f.get(k, 0.0) for k in keys] for f in feats]); y = np.array(y_true)
    for name, clf in [("kNN (k=5)", KNeighborsClassifier(5)), ("SVM (RBF)", SVC())]:
        pred = cross_val_predict(make_pipeline(StandardScaler(), clf), X, y, cv=5)
        print(f"{name:<10} 5-fold accuracy: {accuracy_score(y, pred):.3f}")
