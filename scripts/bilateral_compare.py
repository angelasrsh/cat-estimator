"""Compare bilateral filter strengths side by side.
Usage: python scripts/bilateral_compare.py data/my_cat/<your_photo>.jpg"""
import os, sys
import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit(f"Couldn't read {sys.argv[1]}: check the path")
img = cv2.resize(img, None, fx=0.5, fy=0.5)
row = [cv2.bilateralFilter(img, 9, sc, sc) for sc in (25, 50, 75, 125)]
for im, label in zip([img] + row, ["original", "s=25", "s=50", "s=75", "s=125"]):
    cv2.putText(im, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
os.makedirs("outputs", exist_ok=True)
cv2.imwrite("outputs/bilateral_compare.png", np.hstack([img] + row))
print("saved outputs/bilateral_compare.png")