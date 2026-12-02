"""Stage 10: features -> mood + confidence + human-readable reasons. ROADMAP step 4.3."""


import numpy as np
from . import config as C

# Scale (config.LEVEL_MOOD): 1 relaxed, 2 alert, 3 annoyed, 4 scared

def classify(f):
    """f: merged dict from shape_features + tail_features (+ 'motion_energy' in live mode).
    Returns (mood: str from config.MOODS, confidence: 0-1, reasons: list[str]).

    TODO(you): this is the heart of the project and the part your own knowledge of cats improves most.
    Decide:
    * ORDER of rules: which cue wins when they disagree? (e.g. tail up but body low?)
    A swishing tail (motion) probably overrides a calm posture.
    * THRESHOLDS: start from the ROADMAP table, then tune on data/labeled (not data/heldout!).
    * CONFIDENCE: e.g. how far past the threshold the feature is, or how many cues agree.
    * Missing tail (tail_found == 0): wrapped/hidden tail often means relaxed, but it could also be a bad mask.
    Every reason string you return shows up on the overlay and in the app, so phrase them for humans:
    "tail straight up (78°)", "compact loaf shape (solidity 0.93)".
    """

    votes = []  # (score 1-4, weight, reason)

    hn = f.get("height_norm")          # h / w of the bounding box
    if hn is not None:
        # midpoints between photos: scared 0.55 | loaf 0.69 | annoyed 1.00 | relaxed sits 1.18-1.35
        # Option 2 (after video test): two cues per posture instead of height alone.
        sol_ = f.get("solidity", 0.0)
        tail_seen = f.get("tail_found", 0) >= 0.5          # EMA-smoothed in video, so >= 0.5
        if hn >= 1.10:
            votes.append((1, 1.0, f"sitting upright, settled (h/w {hn:.2f})"))
        elif hn >= 0.90:
            # braced only if something sticks out (annoyed Kirby's swat: solidity 0.92);
            # upright AND compact = ordinary sitting (relaxed videos: 0.97-0.98)
            if sol_ < 0.95:
                votes.append((3, 1.0, f"upright, braced stance (h/w {hn:.2f})"))
            else:
                votes.append((1, 1.0, f"sitting upright, compact (h/w {hn:.2f})"))
        elif hn >= 0.62:
            votes.append((1, 1.0, f"lying down / loaf (h/w {hn:.2f})"))
        elif tail_seen:
            # low + tail visible = slinking (scared Kirby: tail held down)
            votes.append((4, 1.0, f"low, stretched body (h/w {hn:.2f})"))
        else:
            # low + tail hidden/wrapped = curled up lying down (sleeping-curl video)
            votes.append((1, 1.0, f"curled up lying down (h/w {hn:.2f})"))

    lf = f.get("leg_fill")             # fraction of bounding box filled by legs
    if lf is not None:
        #low leg_fill = legs tucked under or stretched out; high leg_fill = crouched
        # Only the "tucked" side votes. Low leg_fill overlaps across moods (relaxed 0.48-0.70,
        # annoyed 0.38, scared 0.42) and relaxed cats lying with legs out were pulled to "alert".
        if lf > 0.55:
            votes.append((1, 1.0, f"legs tucked under (leg_fill {lf:.2f})"))

    sol = f.get("solidity")            # area / convex-hull area
    if sol is not None:
        # relaxed Kirby/Bovik: 0.93-0.98 (compact sit or loaf); annoyed/scared: 0.92
        if 0.925 <= sol <= 0.985:
            votes.append((1, 1.0, f"compact, settled body (solidity {sol:.2f})"))

    arch = f.get("arch")                  # 0-1, 0=flat, 1=arched
    if arch is not None:
        if arch < 0.20:
            votes.append((4, 1.0, f"arched back (arch {arch:.2f})"))
        elif arch < 0.30:
            votes.append((1, 1.0, f"flat back (arch {arch:.2f})"))

    t_found = f.get("tail_found")          # 0/1
    if t_found is not None:
        if t_found == 0:
            # weak evidence: wrapped (relaxed), out of frame, behind furniture, or a missed mask
            votes.append((1, 0.5, "tail hidden or missing (tail_found 0)"))
        else:
            t_angle = f.get("tail_angle_deg")    # -90 straight down, 0 horizontal, +90 straight up
            if t_angle is not None:
                # relaxed Kirby +5° (extended along floor), scared Kirby -62° (tense, down)
                if t_angle < -40:
                    votes.append((4, 2.0, f"tail held down, tense ({t_angle:.0f}°)"))
                elif t_angle > 45:
                    votes.append((2, 1.0, f"tail up ({t_angle:.0f}°)"))          # chart: alert
                else:
                    votes.append((1, 2.0, f"tail extended, loose ({t_angle:.0f}°)"))

    ps = f.get("pupil_size")              # largest round pupil diameter / face width
    if ps is not None:
        # relaxed Kirby 0.09-0.11 | annoyed Kirby 0.14 | scared Kirby 0.20 (cutoffs = midpoints)
        # slit pupils (sunlight) are not round -> not detected -> no vote
        if ps >= 0.17:
            votes.append((4, 1.0, f"wide, fully dilated pupils ({ps:.2f} of face)"))
        elif ps >= 0.12:
            votes.append((3, 1.0, f"large round pupils ({ps:.2f} of face)"))

    if not votes:
        return "unknown", 0.0, ["no usable features"]
    s = np.array([v[0] for v in votes], float)
    w = np.array([v[1] for v in votes], float)
    score = int(np.clip(round(np.average(s, weights=w)), 1, 4))
    conf = float(max(0.0, 1 - np.std(s) / 1.5))          # cues agree -> high confidence (1.5 = max std on 1-4)
    reasons = [r for _, _, r in sorted(votes, key=lambda v: -v[1])]
    return C.LEVEL_MOOD[score], conf, reasons





