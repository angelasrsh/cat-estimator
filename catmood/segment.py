"""Stage 3: build the cat mask. ROADMAP steps 2.3-2.5. All masks are uint8 0/255."""
import cv2
import numpy as np
from . import config as C


def color_mask(img_bgr, box=None, low=C.HSV_LOW, high=C.HSV_HIGH):
    """TODO: HSV threshold for orange fur.
    1. hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    2. m = cv2.inRange(hsv, low, high)
    3. if box: zero everything outside the box (cheap and removes orange furniture elsewhere)."""

    hsv_color = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_color, np.array(low, np.uint8), np.array(high, np.uint8))

    if box is not None:
        # YOLO boxes are floats; slicing needs ints. Clamp to >= 0 so a negative index can't wrap around.
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        mask[:y1, :] = 0
        mask[y2:, :] = 0
        mask[:, :x1] = 0
        mask[:, x2:] = 0

    return mask



def apply_helper(mask, helper, grow=C.HELPER_GROW):
    """Keep only color pixels inside YOLO's coarse outline, grown by `grow` px.
    YOLO says roughly WHERE the cat is (removes same-colored floor/couch outside it);
    the margin lets our color mask decide the exact edge (tail, ears YOLO tends to clip)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    grown = cv2.dilate(helper, k)
    return cv2.bitwise_and(mask, grown), grown


def refine_mask(mask, close_k=C.CLOSE_KERNEL, open_k=C.OPEN_KERNEL, steps=None):
    """Closing -> fill holes -> opening -> keep the largest connected component.
    If `steps` is a dict, each intermediate mask is stored in it (for demos / debug figures)."""

    # 1. Closing: bridge small gaps (tail rings, shadows) so the cat is one blob.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    # 2. Hole fill: paint every outer contour solid, which fills interior holes (cream belly, dark rings).
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = closed.copy()
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)

    # 3. Opening: remove small specks and thin bits of floor/couch that passed the color threshold.
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, open_kernel)

    # 4. Largest connected component: assume the cat is the biggest blob left.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    if n <= 1:  # only background (label 0) found
        largest = np.zeros_like(mask)
    else:
        idx = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1  # +1 because we skipped label 0
        largest = np.where(labels == idx, 255, 0).astype(np.uint8)

    if steps is not None:
        steps.update(closed=closed, filled=filled, opened=opened, largest=largest, n_components=n - 1)
    return largest


def grabcut_refine(img_bgr, box, seed_mask=None, iters=C.GRABCUT_ITERS):
    """TODO: GrabCut initialized with a mask.
    gc = np.full(shape, cv2.GC_BGD); gc[box] = cv2.GC_PR_FGD; gc[seed_mask>0] = cv2.GC_FGD (inside the box)
    cv2.grabCut(img, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    result = where gc in (GC_FGD, GC_PR_FGD) -> 255."""
    raise NotImplementedError("grabcut_refine")


def segment(img_bgr, det, method, dbg=None):
    """Dispatch by method name; used by the pipeline and eval_segmentation.py. (DONE)"""
    box = det["box"] if det else None
    if method == "yolo":
        return det["mask"] if det else np.zeros(img_bgr.shape[:2], np.uint8)
    if method == "yolo+color":
        # YOLO outline replaces the box crop: the box would keep floor around the cat.
        m = color_mask(img_bgr)
        if dbg: dbg.save("color_mask", m)
        if det and det["mask"].any():
            y = det["mask"]
            coverage = cv2.countNonZero(cv2.bitwise_and(m, y)) / cv2.countNonZero(y)
            if coverage < C.MIN_COLOR_COVERAGE:
                # Not an orange cat (gray/black/white fur): the color prior says nothing,
                # so fall back to YOLO's coarse outline and let morphology clean it.
                m = y.copy()
            else:
                m, _ = apply_helper(m, y)
            if dbg: dbg.save("yolo_helper", m)
        m = refine_mask(m)
        if dbg: dbg.save("morph_refined", m)
        return m
    m = color_mask(img_bgr, box)
    if dbg: dbg.save("color_mask", m)
    if method == "color":
        return m
    m = refine_mask(m)
    if dbg: dbg.save("morph_refined", m)
    if method == "color+morph" or box is None:
        return m
    m = grabcut_refine(img_bgr, box, m)
    if dbg: dbg.save("grabcut", m)
    return m
