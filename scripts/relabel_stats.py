"""How often our hand labels agree with Roboflow's original labels (for the paper).

    python scripts/relabel_stats.py data/labeled data/labeled_other

Finds each image's original folder in data/roboflow/train by its file id, maps both labels with
config.canonical_mood, and prints the agreement rate plus which moods were moved where.
"""
import _path  # noqa: F401
import glob, os, re, sys
from collections import Counter
from catmood import config as C

orig = {}
for f in glob.glob("data/roboflow/train/*/*.jpg"):
    key = os.path.basename(f).split("_png")[0]
    orig[key] = os.path.basename(os.path.dirname(f))

for root in sys.argv[1:] or ["data/labeled"]:
    moves, n_same, n = Counter(), 0, 0
    for f in glob.glob(os.path.join(root, "*", "*.*")):
        mine = C.canonical_mood(os.path.basename(os.path.dirname(f))) or "skip"
        key = re.sub(r"^rf_", "", os.path.basename(f)).split("_png")[0].rsplit(".", 1)[0]
        if key not in orig:
            continue
        theirs_raw = orig[key]; theirs = C.canonical_mood(theirs_raw) or "unusable"
        n += 1; n_same += mine == theirs
        if mine != theirs:
            moves[f"{theirs_raw} ({theirs}) -> {mine}"] += 1
    print(f"\n{root}: {n} Roboflow images, agree with original label: {n_same}/{n} = {n_same / max(n, 1):.0%}")
    for m, c in moves.most_common():
        print(f"   {c:3d}  {m}")
