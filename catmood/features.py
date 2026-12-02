"""Stages 5-6: numbers describing posture and tail. ROADMAP steps 4.1-4.2.
Each function returns a flat dict of floats, so features can go to the rules AND to kNN/SVM.

Features follow the cat body-language chart (Kessler & Turner style, scores 1-6):
  Body/Legs column -> shape_features: height_norm, leg_fill, back_slope, arch
  Tail column      -> tail_features:  tail_extension, tail_angle_deg, tail_width_ratio
"""
import cv2
import numpy as np
from . import config as C


def largest_contour(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea) if cs else None


def split_body_tail(mask):
    """Separate the thick body from thin parts (tail, legs) with a morphological opening.
    An opening with a disk removes every part narrower than the disk: that is the body.
    mask - body (a white top-hat) leaves the thin parts. Disk size is RELATIVE to this cat's
    body thickness (distance transform max), so it works at any image scale."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    half_thick = float(dist.max())                       # half of the body's thickest width
    k = max(3, int(2 * C.TAIL_THICKNESS_RATIO * half_thick) | 1)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    body = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk)
    body_c = largest_contour(body)                       # keep the main body blob only
    body = np.zeros_like(mask)
    if body_c is not None:
        cv2.drawContours(body, [body_c], -1, 255, -1)
    thin = cv2.subtract(mask, body)
    return body, thin, dist, half_thick


def shape_features(mask):
    """Body posture numbers (chart 'Body' + 'Legs' columns). Tail is removed first so a long
    extended tail doesn't make a sitting cat look 'long and low'."""
    c = largest_contour(mask)
    if c is None or cv2.contourArea(c) < 50:
        return {}
    body, _, _, _ = split_body_tail(mask)
    bc = largest_contour(body)
    if bc is None:
        bc = c

    x, y, w, h = cv2.boundingRect(bc)
    area = cv2.contourArea(bc)
    hull_area = cv2.contourArea(cv2.convexHull(bc))
    perim = cv2.arcLength(bc, True)
    f = {
        "height_norm": h / w,                              # tall/upright vs long/low (crouch)
        "aspect": w / h,
        "solidity": area / hull_area if hull_area else 0,  # loaf ~0.95, legs out / arched lower
        "circularity": 4 * np.pi * area / perim ** 2 if perim else 0,
    }
    if len(bc) >= 5:
        (_, _), (a1, a2), _ = cv2.fitEllipse(bc)
        maj, mnr = max(a1, a2), min(a1, a2)
        f["eccentricity"] = float(np.sqrt(1 - (mnr / maj) ** 2)) if maj else 0

    hu = cv2.HuMoments(cv2.moments(bc)).flatten()
    for i in range(3):
        f[f"hu{i + 1}"] = float(-np.sign(hu[i]) * np.log10(abs(hu[i]) + 1e-30))

    # leg_fill: how much of the bottom 15% strip of the FULL mask is filled.
    # Legs extended (standing) -> gaps between legs -> low. Lying / crouched on all paws -> high.
    full_x, full_y, full_w, full_h = cv2.boundingRect(c)
    strip = mask[full_y + int(0.85 * full_h): full_y + full_h, full_x: full_x + full_w]
    f["leg_fill"] = float(np.count_nonzero(strip.max(axis=0)) / full_w) if strip.size else 0

    # Top edge of the body, column by column (y of first body pixel; smaller y = higher).
    cols = body[y: y + h, x: x + w] > 0
    has = cols.any(axis=0)
    top = np.where(has, cols.argmax(axis=0), h).astype(float)
    if has.sum() >= 10:
        xs = np.arange(w)[has]
        ts = top[has]
        n = len(ts)
        left = h - np.median(ts[: n // 3])                 # height of the back at each end
        right = h - np.median(ts[-n // 3:])
        f["top_left"], f["top_right"] = left / h, right / h  # back_slope needs rear side (from tail)
        # arch: how far the middle of the back rises above the straight line joining its ends.
        line = np.interp(xs, [xs[0], xs[-1]], [ts[0], ts[-1]])
        mid = slice(n // 4, 3 * n // 4)
        f["arch"] = float(np.max(line[mid] - ts[mid]) / w) if n >= 4 else 0
    return f


def tail_features(mask, dbg=None):
    """Find the tail and describe it (chart 'Tail' column).
    1. split_body_tail: opening removes thin parts -> body; mask - body -> thin parts (tail + legs)
    2. candidates = connected thin pieces, tried farthest-reaching first. Must be long enough to count.
    3. base = pixel touching the body, tip = pixel farthest from the body.
    4. leg check: skip pieces that are thick AND attached low (stretched legs / swatting paws).
    Returns tail_found, tail_extension, tail_angle_deg, tail_len_ratio, tail_width_ratio, tail_side."""
    none = {"tail_found": 0.0}
    body, thin, _, half_thick = split_body_tail(mask)
    bc = largest_contour(body)
    if bc is None or half_thick == 0:
        return none
    hull = cv2.convexHull(bc)
    (_, _), (rw, rh), _ = cv2.minAreaRect(bc)
    body_len = max(rw, rh)

    # Small opening removes 1-2 px slivers left along the body edge by the subtraction.
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels = cv2.connectedComponents(thin)

    cands = []
    for i in range(1, n):
        ys, xs = np.nonzero(labels == i)
        if len(xs) < 20:
            continue
        # signed distance to body hull: negative = outside the hull
        d = np.array([-cv2.pointPolygonTest(hull, (float(px), float(py)), True)
                      for px, py in zip(xs[::3], ys[::3])])
        cands.append((d.max(), i, xs, ys))
    cands.sort(key=lambda c: -c[0])                      # farthest-reaching first

    body_dist = cv2.distanceTransform(255 - body, cv2.DIST_L2, 5)
    _, by, _, bh = cv2.boundingRect(bc)
    chosen, rejected = None, []
    for reach, i, xs, ys in cands:
        piece = (labels == i).astype(np.uint8) * 255
        # Base = pixel closest to the body; tip = pixel farthest from the body.
        vals = body_dist[ys, xs]
        bi, ti = int(vals.argmin()), int(vals.argmax())
        base, tip = (int(xs[bi]), int(ys[bi])), (int(xs[ti]), int(ys[ti]))
        seg_len = float(np.hypot(tip[0] - base[0], tip[1] - base[1]))
        pd = cv2.distanceTransform(piece, cv2.DIST_L2, 5)
        width = 2 * float(np.median(pd[pd > 0])) if (pd > 0).any() else 0
        if seg_len < C.MIN_TAIL_LEN_RATIO * body_len:
            continue                                     # too short: ear, toes
        width_ratio = width / (2 * half_thick)
        if width_ratio < C.TAIL_MIN_WIDTH_RATIO:
            continue                                     # too thin: ear tip / mask sliver
        # Leg check: legs/paws are THICKER than the tail and attach LOW on the body.
        # Require both, so a bushy (thick) tail or a low-hanging thin tail is still kept.
        base_y = (base[1] - by) / bh                     # 0 = top of body, 1 = bottom
        if width_ratio > C.LEG_WIDTH_RATIO and base_y > C.LEG_BASE_Y:
            rejected.append(piece)
            continue
        chosen = (reach, piece, base, tip, seg_len, width)
        break

    def save_vis(piece=None, base=None, tip=None):
        """Debug picture: gray body, orange tail, red = pieces rejected as legs, cyan = body hull."""
        if dbg is None:
            return
        vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) // 3
        vis[body > 0] = (90, 90, 90)
        for r in rejected:
            vis[r > 0] = (60, 60, 230)
        cv2.drawContours(vis, [hull], -1, (255, 200, 0), 2)
        if piece is not None:
            vis[piece > 0] = (0, 200, 255)
            cv2.circle(vis, base, 6, (0, 255, 0), -1)
            cv2.circle(vis, tip, 6, (0, 0, 255), -1)
            cv2.line(vis, base, tip, (255, 255, 255), 2)
        if hasattr(dbg, "save"):
            dbg.save("tail", vis)
        elif isinstance(dbg, dict):
            dbg.update(tail_vis=vis, tail_piece=piece, body=body, base=base, tip=tip, rejected_legs=rejected)

    if chosen is None:
        save_vis()
        return none   # nothing tail-like sticking out: wrapped / hidden (or only legs visible)
    reach, piece, base, tip, seg_len, width = chosen

    dx, dy = tip[0] - base[0], base[1] - tip[1]          # dy > 0 = tip above base
    f = {
        "tail_found": 1.0,
        # chart: 1 relaxed = "extended"; 3-6 = "close to the body"
        "tail_extension": float(max(reach, 0) / body_len),
        # +90 straight up, 0 horizontal, -90 straight down (direction-free: abs(dx))
        "tail_angle_deg": float(np.degrees(np.arctan2(dy, abs(dx)))),
        "tail_len_ratio": seg_len / body_len,
        # chart 6 terrified = "tail bushy": tail width vs body thickness
        "tail_width_ratio": width / (2 * half_thick),
        # which side the tail leaves the body: +1 right, -1 left (rear side for back_slope)
        "tail_side": 1.0 if base[0] > cv2.boundingRect(bc)[0] + cv2.boundingRect(bc)[2] / 2 else -1.0,
    }
    save_vis(piece, base, tip)
    return f


# ---------------------------------------------------------------------------------------------
# Eyes / pupils (chart 'Eyes' column: 1 relaxed "pupils slit to normal" ... 5-6 "fully dilated")
# Pipeline: ears -> face box -> round dark blobs (pupils) -> pupil diameter / face width.
# Slit pupils (bright light) are elongated and fail the roundness test, so they cast no vote.
# ---------------------------------------------------------------------------------------------

def find_ears(mask):
    """Ears = thin pieces (same body/thin split as the tail) attached in the top 35% of the body
    and pointing up. Returns up to 2 as (base_xy, tip_xy, length); a pair must be similar in
    length and a plausible distance apart, otherwise only the longest single ear is kept."""
    body, thin, _, _ = split_body_tail(mask)
    bc = largest_contour(body)
    if bc is None:
        return []
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, by, _, bh = cv2.boundingRect(bc)
    bd = cv2.distanceTransform(255 - body, cv2.DIST_L2, 5)
    n, lab = cv2.connectedComponents(thin)
    ears = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 20:
            continue
        v = bd[ys, xs]
        base = np.array((xs[v.argmin()], ys[v.argmin()]), float)
        tip = np.array((xs[v.argmax()], ys[v.argmax()]), float)
        if (base[1] - by) / bh > 0.35 or tip[1] > base[1]:      # must attach high and point up
            continue
        ears.append((base, tip, float(np.linalg.norm(tip - base))))
    ears.sort(key=lambda e: -e[2])
    for i in range(len(ears)):
        for j in range(i + 1, len(ears)):
            a, b = ears[i], ears[j]
            gap = np.linalg.norm(a[0] - b[0])
            if min(a[2], b[2]) / max(a[2], b[2]) > 0.4 and 0.8 * max(a[2], b[2]) < gap < 5 * max(a[2], b[2]):
                return [a, b]
    return ears[:1]


def face_box(mask, shape):
    """Face = box just below the ears: width 1.6x the ear gap (or 3x a single ear's length)."""
    ears = find_ears(mask)
    if not ears:
        return None, ears
    if len(ears) == 2:
        (b1, _, _), (b2, _, _) = ears
        cx, top, fw = (b1[0] + b2[0]) / 2, min(b1[1], b2[1]), 1.6 * abs(b1[0] - b2[0])
    else:
        (b1, _, L), = ears
        fw = 3.0 * L
        cx, top = b1[0] + (fw / 3 if b1[0] < shape[1] / 2 else -fw / 3), b1[1]   # face is toward the middle
    fw = max(fw, 40)
    x1, y1 = int(max(0, cx - fw / 2)), int(max(0, top))
    x2, y2 = int(min(shape[1], cx + fw / 2)), int(min(shape[0], top + C.FACE_H_RATIO * fw))
    return ((x1, y1, x2, y2) if x2 - x1 > 20 and y2 - y1 > 20 else None), ears


def _round_dark_blobs(gray, fw):
    p = cv2.SimpleBlobDetector_Params()
    p.filterByColor, p.blobColor = True, 0                        # dark blobs
    p.minThreshold, p.maxThreshold, p.thresholdStep = 10, 120, 10
    p.filterByArea, p.minArea, p.maxArea = True, (0.025 * fw) ** 2, (0.40 * fw) ** 2
    p.filterByCircularity, p.minCircularity = True, 0.6          # tabby stripes are not round
    p.filterByInertia, p.minInertiaRatio = True, 0.4             # slit pupils / stripes are elongated
    p.filterByConvexity, p.minConvexity = True, 0.8
    return cv2.SimpleBlobDetector_create(p).detect(gray)


def eye_features(img_bgr, mask, dbg=None):
    """Pupil dilation from round, very dark blobs inside the face box.
    Two passes: raw gray, and gray after a morphological OPENING that erases the white catchlight
    reflection (which otherwise notches a big pupil so it fails the roundness test). Detections from
    both passes are merged, keeping the larger one at each spot.
    Returns pupil_found, pupil_size (largest pupil diameter / face width), pupil_count."""
    box, ears = face_box(mask, img_bgr.shape)
    if box is None:
        return {"pupil_found": 0.0}
    x1, y1, x2, y2 = box
    fw, fh = x2 - x1, y2 - y1
    gray = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    k = max(3, int(0.04 * fw) | 1)
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    pupils = []                                                  # (x, y, diameter) in face coords
    for g in (gray, opened):
        for kp in _round_dark_blobs(g, fw):
            x, y, d = kp.pt[0], kp.pt[1], kp.size
            if not (0.15 * fh < y < 0.9 * fh) or g[int(y), int(x)] >= C.PUPIL_MAX_V:
                continue                                         # outside eye band, or not truly dark
            near = [q for q in pupils if np.hypot(q[0] - x, q[1] - y) < max(q[2], d)]
            if near:
                if d > near[0][2]:
                    pupils[pupils.index(near[0])] = (x, y, d)
            else:
                pupils.append((x, y, d))
    pupils = sorted(pupils, key=lambda q: -q[2])[:2]

    if dbg is not None and isinstance(dbg, dict):
        dbg.update(face_box=box, ears=ears, pupils=[(x1 + x, y1 + y, d) for x, y, d in pupils])
    if not pupils:
        return {"pupil_found": 0.0}                              # slit pupils, closed eyes, or not visible
    return {"pupil_found": 1.0, "pupil_size": float(pupils[0][2] / fw), "pupil_count": float(len(pupils))}
