"""Interactive HSV range tuner: find your cat's orange. Copy the final values into catmood/config.py.
Usage: python scripts/hsv_picker.py data/my_cat/loaf.jpg"""
import _path  # noqa: F401
import sys
import cv2
import numpy as np
from catmood import config as C

img = cv2.imread(sys.argv[1])
# optional start values: hsv_picker.py img.jpg Hlo Slo Vlo Hhi Shi Vhi (defaults to config)
if len(sys.argv) == 8:
    v = list(map(int, sys.argv[2:])); C.HSV_LOW, C.HSV_HIGH = tuple(v[:3]), tuple(v[3:])
s = 800 / max(img.shape[:2]); img = cv2.resize(img, None, fx=min(s, 1), fy=min(s, 1))
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
W = "HSV picker (q to quit and print values)"
cv2.namedWindow(W)
for name, val, mx in [("H lo", C.HSV_LOW[0], 179), ("H hi", C.HSV_HIGH[0], 179), ("S lo", C.HSV_LOW[1], 255),
                      ("S hi", C.HSV_HIGH[1], 255), ("V lo", C.HSV_LOW[2], 255), ("V hi", C.HSV_HIGH[2], 255)]:
    cv2.createTrackbar(name, W, val, mx, lambda _: None)
lo, hi = tuple(C.HSV_LOW), tuple(C.HSV_HIGH)
while True:
    if cv2.getWindowProperty(W, cv2.WND_PROP_VISIBLE) < 1:  # closed with X -> treat like q
        break
    g = lambda n: cv2.getTrackbarPos(n, W)
    lo, hi = (g("H lo"), g("S lo"), g("V lo")), (g("H hi"), g("S hi"), g("V hi"))
    m = cv2.inRange(hsv, lo, hi)
    cv2.imshow(W, np.hstack([img, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)]))
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break
print(f"HSV_LOW = {lo}\nHSV_HIGH = {hi}")
