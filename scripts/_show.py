"""Show an image in a window sized to fit the screen, keeping its aspect ratio."""
import cv2
import numpy as np


def screen_size(default=(1600, 900)):
    try:  # Windows: real screen size in pixels
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return default


def grid(tiles, per_row=2):
    """Arrange equally tall tiles in rows; pad short rows with black so they stack."""
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    return np.vstack(rows)


def show(title, img, fill=0.9):
    """Open a resizable window that fits `fill` of the screen without distorting the image."""
    sw, sh = screen_size()
    s = min(fill * sw / img.shape[1], fill * sh / img.shape[0])
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(title, int(img.shape[1] * s), int(img.shape[0] * s))
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
