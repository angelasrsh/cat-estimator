"""Stage 7-8 (live only): tail motion + temporal smoothing. ROADMAP step 4.5."""
from collections import Counter, deque
import cv2
import numpy as np
from . import config as C


def tail_motion_energy(prev_gray, gray, roi_mask):
    """TODO: how much is the tail region moving between frames?
    Option A (simple): mean of cv2.absdiff(prev_gray, gray) inside roi_mask.
    Option B (better, a paper comparison!): cv2.calcOpticalFlowFarneback -> mean flow magnitude in roi_mask.
    Return a float; compare against config.SWISH_ENERGY_THRESH."""
    raise NotImplementedError("tail_motion_energy")


class EMA:
    """Exponential moving average of a feature dict: s_t = a*x_t + (1-a)*s_{t-1}. (DONE)"""
    def __init__(self, alpha=C.EMA_ALPHA):
        self.alpha, self.state = alpha, None

    def update(self, feats):
        if self.state is None:
            self.state = dict(feats)
        else:
            for k, v in feats.items():
                self.state[k] = self.alpha * v + (1 - self.alpha) * self.state.get(k, v)
        return dict(self.state)


class MoodVote:
    """Majority vote over the last N frame labels: stops flicker. (DONE)"""
    def __init__(self, n=C.VOTE_WINDOW):
        self.q = deque(maxlen=n)

    def update(self, mood):
        self.q.append(mood)
        return Counter(self.q).most_common(1)[0][0]
