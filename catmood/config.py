"""All tunable numbers live here, so every change can be logged in decisions.md."""

# --- Preprocessing ---
MAX_SIDE = 960                 # resize longest side (speed vs. detail)
DENOISE = "bilateral"          # "gaussian" | "median" | "bilateral" | "none"
CONTRAST = "clahe"             # "clahe" | "hist_eq" | "none"
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# --- Detection ---
YOLO_WEIGHTS = "yolov8n-seg.pt"
YOLO_CONF = 0.35
COCO_CAT_CLASS = 15

# --- Color prior (OpenCV HSV: H 0-179, S/V 0-255). Tune with scripts/hsv_picker.py ---
HSV_LOW = (5, 43, 47)
HSV_HIGH = (26, 255, 255)

# --- Morphology ---
CLOSE_KERNEL = 9
OPEN_KERNEL = 5
MIN_COLOR_COVERAGE = 0.3       # color mask covers < 30% of YOLO outline -> not orange, use YOLO mask
HELPER_GROW = 4               # px to grow YOLO's outline before ANDing with the color mask
                               # (15 let ~5.8k px of same-colored wood floor back in on kirby_relaxed1)

# --- Segmentation method used by the pipeline ---
#   "yolo" | "color" | "color+morph" | "yolo+color" | "grabcut" (not implemented, cut)
SEG_METHOD_PHOTO = "yolo+color"
SEG_METHOD_LIVE = "yolo+color"     # was color+morph: box crop kept the wood floor (decisions.md)
GRABCUT_ITERS = 5

# --- Tail ---
TAIL_THICKNESS_RATIO = 0.35    # tail = pixels thinner than this x max body thickness
MIN_TAIL_LEN_RATIO = 0.25      # tail branch length vs. body length
TAIL_MIN_WIDTH_RATIO = 0.04    # thinner than this = ear / sliver (ear 0.02 vs tails 0.07 at MAX_SIDE)
# Leg-vs-tail check: a thin piece is a LEG if it is thick AND attached low on the body.
# Measured: tails width 0.08/0.08, base 0.66/0.60; legs width 0.11/0.13, base 0.75/0.89
LEG_WIDTH_RATIO = 0.10         # piece width / body thickness
LEG_BASE_Y = 0.70              # attach point height in body box (0 top, 1 bottom)

# --- Eyes / pupils ---
FACE_H_RATIO = 1.2             # face box height / width (box starts at the ear bases)
PUPIL_MAX_V = 60               # pupil centre must be darker than this (forehead stripe dots were 73-94)

# --- Live ---
DETECT_EVERY = 3               # run YOLO every N frames
EMA_ALPHA = 0.3
VOTE_WINDOW = 15               # frames in the mood majority vote
SWISH_ENERGY_THRESH = 12.0     # tune on your swish vs. loaf videos

MOODS = ["relaxed", "friendly", "alert", "playful", "annoyed", "scared", "unknown"]

# Mood -> level on our adapted body-language chart (Kessler & Turner style, originally 1-6):
#   chart 1 relaxed              -> 1 relaxed   (friendly = same level)
#   chart 2 alert + 3 tense      -> 2 alert     (no clear visual line between alert and tense)
#   (new, between tense/anxious) -> 3 annoyed
#   chart 4 anxious + 5 fearful + 6 terrified -> 4 scared
# playful and unknown are NOT on the fear/stress scale (None): classify() must pick them by
# their own rule (e.g. motion / play posture), never by averaging levels.
MOOD_LEVEL = {"relaxed": 1, "friendly": 1, "alert": 2, "annoyed": 3, "scared": 4,
              "playful": None, "unknown": None}
LEVEL_MOOD = {1: "relaxed", 2: "alert", 3: "annoyed", 4: "scared"}   # rounded score -> name

# Other label names (Roboflow folders, chart words, filenames) -> our MOODS. None = skip image.
LABEL_ALIASES = {
    "relaxed": "relaxed", "friendly": "relaxed", "calm": "relaxed",
    "alert": "alert", "attentive": "alert", "tense": "alert",
    "annoyed": "annoyed", "angry": "annoyed", "attentive uncomfortable": "annoyed",
    "scared": "scared", "uncomfortable": "scared", "anxious": "scared",
    "fearful": "scared", "terrified": "scared",
    "playful": "playful",
    "sad": None, "no clear emotion recognizable": None, "unlabeled": None, "unknown": None,
}


def canonical_mood(label):
    """Normalize any label to our MOODS (friendly counts as relaxed). Returns None to skip."""
    key = label.strip().lower()
    return LABEL_ALIASES.get(key, key if key in MOODS else None)


def label_from_filename(name):
    """Find the mood word anywhere in a filename: kirby_relaxed1.jpg, relaxed2_bovik.jpg -> 'relaxed'.
    Returns None if no part of the name is a known mood/alias."""
    import os, re
    stem = os.path.splitext(os.path.basename(name))[0]
    for tok in re.split(r"[_\-\s]+", stem):
        tok = re.sub(r"\d+$", "", tok)
        if tok.lower() in LABEL_ALIASES or tok.lower() in MOODS:
            return canonical_mood(tok)
    return None


# friendly shares relaxed's color/emoji (same level); scale runs green -> blue -> red -> gray.
MOOD_COLORS_BGR = {
    "relaxed": (180, 200, 80), "friendly": (180, 200, 80), "alert": (255, 200, 60),
    "playful": (200, 100, 255), "annoyed": (60, 60, 230), "scared": (130, 130, 130),
    "unknown": (200, 200, 200),
}
MOOD_EMOJI = {"relaxed": "🟩", "friendly": "🟩", "alert": "🟦", "playful": "🟪",
              "annoyed": "🟥", "scared": "⬛", "unknown": "⬜"}
