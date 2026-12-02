"""Stage 1: resize, denoise, contrast. ROADMAP step 2.1."""
import cv2
from . import config as C


def resize(img, max_side=C.MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def denoise(img, method=C.DENOISE):
    """TODO: implement 'gaussian', 'median', 'bilateral'.
    Hint: cv2.GaussianBlur, cv2.medianBlur, cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace).
    Bilateral smooths flat fur but keeps the cat/background edge, which is why you'd pick it (log it!)."""
    
    denoised_img = cv2.bilateralFilter (img, d = 9, sigmaColor = 125, sigmaSpace = 125)
    gaussian_img = cv2.GaussianBlur(img, (5, 5), 0)
    median_img = cv2.medianBlur(img, 5)

    if method == "bilateral":   
        return denoised_img
    elif method == "gaussian":
        return gaussian_img
    elif method == "median":
        return median_img
    elif method == "none":
        return img
    else:
        raise NotImplementedError(f"denoise method {method}")
    



def enhance_contrast(img, method=C.CONTRAST):
    """TODO: 'clahe' = BGR->Lab, cv2.createCLAHE(clipLimit, tileGridSize).apply(L), merge, ->BGR.
    'hist_eq' = cv2.equalizeHist on L (global), for the ablation comparison."""
    
    
    if method == "none":
        return img

    # Work on lightness only (Lab L channel) so hue/saturation stay intact for the HSV orange mask later.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    L, a, b = cv2.split(lab)

    if method == "clahe":
        # Local equalization per tile; clipLimit caps how much any tile's histogram can stretch (limits noise boost).
        clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_TILE)
        L = clahe.apply(L)
    elif method == "hist_eq":
        # Global equalization over the whole image: the baseline for the ablation comparison.
        L = cv2.equalizeHist(L)
    else:
        raise ValueError(f"unknown contrast method: {method!r}")

    return cv2.cvtColor(cv2.merge((L, a, b)), cv2.COLOR_Lab2BGR)
