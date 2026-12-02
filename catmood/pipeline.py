"""Glues every stage together. (DONE)
Any stage still raising NotImplementedError is skipped with a fallback and listed in result['skipped'].
So the live tracker runs on day 1 with detection only, and lights up as you implement each TODO."""
import time
import cv2
import numpy as np
from . import config as C
from .preprocess import resize, denoise, enhance_contrast
from .segment import segment
from .features import shape_features, tail_features, eye_features
from .motion import tail_motion_energy, EMA, MoodVote
from .classify import classify


class CatMoodPipeline:
    def __init__(self, live=False, detector=None):
        self.live = live
        if detector is None:
            from .detect import CatDetector
            detector = CatDetector()
        self.detector = detector
        self.seg_method = C.SEG_METHOD_LIVE if live else C.SEG_METHOD_PHOTO
        self.frame_i, self.last_det, self.prev_gray = 0, None, None
        self.ema, self.vote = EMA(), MoodVote()

    def _try(self, name, fn, fallback, skipped, *args, **kw):
        try:
            return fn(*args, **kw)
        except NotImplementedError:
            skipped.append(name)
            return fallback

    def run(self, img, dbg=None):
        t0, skipped, res = time.perf_counter(), [], {}
        img = resize(img)
        if dbg: dbg.save("input", img)
        x = self._try("denoise", denoise, img, skipped, img)
        dn = x                       # pre-CLAHE copy: pupil darkness is measured before contrast stretch
        x = self._try("contrast", enhance_contrast, x, skipped, x)
        if dbg: dbg.save("preprocessed", x)

        # Detection (every N frames in live mode, reuse the box in between)
        if not self.live or self.frame_i % C.DETECT_EVERY == 0 or self.last_det is None:
            self.last_det = self.detector.detect(x)
        self.frame_i += 1
        det = res["det"] = self.last_det
        if dbg and det:
            d = x.copy(); cv2.rectangle(d, det["box"][:2], det["box"][2:], (0, 255, 0), 2)
            dbg.save("detect", d)
        if det is None:
            return {**res, "mood": "unknown", "confidence": 0, "reasons": ["no cat found"],
                    "mask": None, "skipped": skipped, "image": x, "ms": _ms(t0)}

        mask = self._try("segment", segment, det["mask"], skipped, x, det, self.seg_method, dbg)
        feats = {}
        feats.update(self._try("shape", shape_features, {}, skipped, mask))
        geo = {}                     # tail/face geometry for the overlay (not used by classify)
        feats.update(self._try("tail", tail_features, {}, skipped, mask, dbg if dbg else geo))
        if mask is not None and mask.any():
            feats.update(self._try("eyes", eye_features, {}, skipped, dn, mask, geo))

        if self.live:
            gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                feats["motion_energy"] = self._try("motion", tail_motion_energy, 0.0, skipped,
                                                   self.prev_gray, gray, mask)
            self.prev_gray = gray
            if feats:
                feats = self.ema.update(feats)

        mood, conf, reasons = self._try("classify", classify, ("unknown", 0.0, []), skipped, feats)
        if self.live:
            mood = self.vote.update(mood)
        res["tail_line"] = (geo["base"], geo["tip"]) if geo.get("tail_piece") is not None else None
        res["face_box"], res["pupils"] = geo.get("face_box"), geo.get("pupils", [])
        return {**res, "mood": mood, "confidence": conf, "reasons": reasons, "features": feats,
                "mask": mask, "skipped": skipped, "image": x, "ms": _ms(t0)}


def _ms(t0):
    return (time.perf_counter() - t0) * 1000
