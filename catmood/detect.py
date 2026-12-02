"""Localization only: where is the cat? (DONE for you.) All mood logic is your own DIP."""
import cv2
import numpy as np
from . import config as C


class CatDetector:
    def __init__(self, weights=C.YOLO_WEIGHTS, conf=C.YOLO_CONF):
        from ultralytics import YOLO  # imported here so other modules work without it
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, img_bgr):
        """Returns {'box': (x1,y1,x2,y2), 'mask': uint8 0/255 full-size, 'conf': float} or None."""
        r = self.model.predict(img_bgr, classes=[C.COCO_CAT_CLASS], conf=self.conf, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return None
        i = int(r.boxes.conf.argmax())
        box = tuple(int(v) for v in r.boxes.xyxy[i].tolist())
        mask = np.zeros(img_bgr.shape[:2], np.uint8)
        if r.masks is not None:
            poly = r.masks.xy[i].astype(np.int32)  # polygon already in original image coords
            if len(poly) >= 3:
                cv2.fillPoly(mask, [poly], 255)
        return {"box": box, "mask": mask, "conf": float(r.boxes.conf[i])}
