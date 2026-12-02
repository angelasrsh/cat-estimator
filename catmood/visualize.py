"""The 'mood filter' overlay. (DONE; restyle freely.)"""
import cv2
import numpy as np
from . import config as C


def overlay(img, result, fps=None):
    out = img.copy()
    mood = result.get("mood", "unknown")
    color = C.MOOD_COLORS_BGR.get(mood, (200, 200, 200))
    mask = result.get("mask")
    if mask is not None and mask.any():
        tint = np.zeros_like(out); tint[:] = color
        out = np.where(mask[..., None] > 0, cv2.addWeighted(out, 0.6, tint, 0.4, 0), out)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, color, 2)
    lw = max(2, out.shape[1] // 400)                         # line width scales with frame size
    det = result.get("det")
    if det:                                                  # YOLO localization (white, labeled)
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), lw)
        _text(out, f"YOLO cat {det.get('conf', 0):.0%}", (x1 + 8, y2 - 10), 0.6, (255, 255, 255), 2)
    if result.get("tail_line"):                              # our tail: base (green) -> tip (yellow)
        b, t = result["tail_line"]
        cv2.line(out, tuple(map(int, b)), tuple(map(int, t)), (0, 255, 255), lw + 1)
        cv2.circle(out, tuple(map(int, b)), lw + 4, (0, 255, 0), -1)
        cv2.circle(out, tuple(map(int, t)), lw + 4, (0, 255, 255), -1)
        _text(out, "tail", (int(t[0]) + 8, int(t[1])), 0.55, (0, 255, 255), 2)
    if result.get("face_box") and result.get("pupils"):      # face box (from ears), only when pupils were found
        fx1, fy1, fx2, fy2 = result["face_box"]
        cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (255, 200, 0), lw)
        _text(out, "face", (fx1 + 4, fy2 - 8), 0.5, (255, 200, 0), 1)
        for px, py, d in result.get("pupils", []):
            cv2.circle(out, (int(px), int(py)), max(4, int(d / 2)), (255, 0, 255), lw)
    label = f"{mood.upper()}  {result.get('confidence', 0):.0%}"
    _text(out, label, (12, 38), 1.1, color, 3)
    for i, r in enumerate(result.get("reasons", [])[:4]):
        _text(out, "- " + r, (12, 72 + 26 * i), 0.65, (255, 255, 255), 2)
    skipped = result.get("skipped", [])
    if skipped:
        _text(out, "TODO: " + ", ".join(skipped), (12, out.shape[0] - 14), 0.5, (0, 200, 255), 1)
    if fps is not None:
        _text(out, f"{fps:.1f} FPS", (out.shape[1] - 130, 30), 0.7, (255, 255, 255), 2)
    return out


def _text(img, s, org, scale, color, th):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def side_panel(result, height, history, truth=None, agree=None, width=420):
    """Panel shown to the RIGHT of the video: big mood label, confidence bar, reasons,
    and a timeline strip of recent moods (one colored tick per frame)."""
    p = np.full((height, width, 3), 28, np.uint8)
    mood = result.get("mood", "unknown")
    color = C.MOOD_COLORS_BGR.get(mood, (200, 200, 200))
    conf = float(result.get("confidence", 0))
    _text(p, "KIRBY'S MOOD", (20, 40), 0.8, (200, 200, 200), 2)
    _text(p, mood.upper(), (20, 105), 1.7, color, 4)
    # confidence bar
    cv2.rectangle(p, (20, 125), (width - 20, 145), (70, 70, 70), -1)
    cv2.rectangle(p, (20, 125), (20 + int((width - 40) * conf), 145), color, -1)
    _text(p, f"confidence {conf:.0%}", (20, 172), 0.6, (220, 220, 220), 1)
    # reasons
    y = 215
    _text(p, "why:", (20, y), 0.65, (200, 200, 200), 1)
    for r in result.get("reasons", [])[:6]:
        y += 30
        _text(p, "- " + (r if len(r) <= 40 else r[:38] + ".."), (20, y), 0.55, (255, 255, 255), 1)
    # timeline of recent moods
    ty = height - 110
    _text(p, "recent frames", (20, ty - 10), 0.55, (200, 200, 200), 1)
    n = len(history)
    if n:
        w = (width - 40) / n
        for i, m in enumerate(history):
            c = C.MOOD_COLORS_BGR.get(m, (200, 200, 200))
            cv2.rectangle(p, (20 + int(i * w), ty), (20 + int((i + 1) * w), ty + 30), c, -1)
    # legend + ground truth
    lx = 20
    for m in ("relaxed", "alert", "annoyed", "scared"):
        cv2.rectangle(p, (lx, ty + 45), (lx + 14, ty + 59), C.MOOD_COLORS_BGR[m], -1)
        _text(p, m, (lx + 18, ty + 58), 0.45, (220, 220, 220), 1)
        lx += 95
    if truth:
        s = f"label: {truth}" + (f"   agree {agree:.0%}" if agree is not None else "")
        _text(p, s, (20, height - 18), 0.6, (180, 255, 180), 1)
    return p
