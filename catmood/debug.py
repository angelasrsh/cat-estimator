"""Saves every pipeline stage as an image. These become your video's 'how it works' visuals."""
import os
import cv2
import numpy as np


class DebugSaver:
    def __init__(self, out_dir="outputs/debug", enabled=True):
        self.out_dir, self.enabled, self.images = out_dir, enabled, []
        if enabled:
            os.makedirs(out_dir, exist_ok=True)

    def save(self, name, img):
        if not self.enabled or img is None:
            return
        if img.ndim == 2:  # masks -> 3-channel for viewing
            img = cv2.cvtColor(img if img.max() > 1 else img * 255, cv2.COLOR_GRAY2BGR)
        idx = len(self.images) + 1
        cv2.imwrite(os.path.join(self.out_dir, f"{idx:02d}_{name}.png"), img)
        self.images.append((name, img))

    def save_grid(self, cols=3, cell_w=420):
        """Contact sheet of all stages, captioned: one image for a slide or the video."""
        if not self.enabled or not self.images:
            return
        cells = []
        for name, img in self.images:
            h = int(img.shape[0] * cell_w / img.shape[1])
            c = cv2.resize(img, (cell_w, h))
            cv2.putText(c, name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(c, name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cells.append(c)
        ch = max(c.shape[0] for c in cells)
        cells = [cv2.copyMakeBorder(c, 0, ch - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cells]
        while len(cells) % cols:
            cells.append(np.zeros_like(cells[0]))
        rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
        cv2.imwrite(os.path.join(self.out_dir, "grid.png"), np.vstack(rows))
