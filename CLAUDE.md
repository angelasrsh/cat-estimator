# Cat Mood Filter: project briefing for Claude

## What this is
Digital Image Processing (CU Boulder grad course) final project, solo. Estimates a cat's emotional state from
body posture and tail using **classical image processing**, with a live video tracker and a phone check-in app.
Developer: Windows laptop + iPhone. Grading is the professor's judgment of **visible effort** and DIP understanding.

## Deadlines
- **Video (5 min): Wed Dec 2, 3pm Mountain.** Target submit 2pm. Code freeze Tue Dec 1, ~11pm-midnight (moved from 6pm). Wed morning = editing only.
- IEEE paper: started after the video (Wed afternoon onward). `decisions.md` feeds its Method section.

## Rules for helping
- The developer must be able to explain every line in the video, so prefer explaining + hints over writing
  whole DIP stages unasked. `classify()` is theirs to design.
- YOLO is approved by the professor, but **only for localization** (box + coarse mask). All mood logic is our own DIP.
- Keep everything in Python (no Unity). Time is extremely short: favor the simplest working version.
- When a design choice is made, suggest a one-line entry for `decisions.md` (what / alternatives / why / evidence).

## Classification scale (from a cat body-language chart, Kessler & Turner Cat Stress Score style)
Ordinal 1-6: relaxed, alert, tense, anxious, fearful, terrified. Body + tail cues only (no face/ears/pupils yet).
Features → votes: `height_norm` (h/w), `leg_fill` (bottom 15% strip fill), `tail_extension` (tip-to-hull dist / body len),
`tail_angle`, `back_slope` (rear vs front top-edge height; tail side = rear), `arch` (top-contour bulge),
tail bushiness relative to this cat's normal. Score = weighted mean of votes, rounded; confidence from vote spread.
Each reason is a human-readable string shown on the overlay.

## Pipeline (catmood/)
preprocess (bilateral d=9 σ=75 photos / d=5 live, CLAHE on Lab L) → detect.py (YOLOv8n-seg, COCO cat=15, DONE)
→ segment.py (HSV orange mask → closing → hole fill → opening → largest CC; GrabCut optional) → features.py
→ motion.py (EMA + majority vote DONE; tail motion via absdiff, optional) → classify.py → visualize.py (DONE).
`pipeline.py` skips any stage that raises NotImplementedError and lists it on the overlay.
The cat is orange tabby with a bushy ringed (raccoon-like) tail: wood floors/tan couches confuse the HSV mask; cream belly and dark tail rings leave holes.

## Scripts
`run_photo.py <img|dir> --debug` · `live_tracker.py --source <cam idx|video.mp4> --record out.mp4` (iPhone via Camo/iVCam/Iriun)
· `hsv_picker.py` · `extract_frames.py` · `eval_segmentation.py` (IoU/Dice vs Oxford-IIIT Pet trimaps) · `eval_mood.py`
· `relabel.py` (curate the noisy Roboflow cat-emotion set; `--stats` gives the label-agreement rate) · `bilateral_compare.py`
App: `python app/app.py` → Flask "Daily Cat" (daily check-in, mood calendar, streak, Wordle-style share text).

## Scope (cut list)
Keep: HSV + morphology, shape + simple tail features, rules, live tracker recording, app recording,
one segmentation comparison (YOLO vs color+morph), accuracy on a curated ~100-image set.
Cut unless ahead: GrabCut, skeleton tail, optical flow, ears/eyes, kNN/SVM, daily puzzle, journal tags.

## Status
- working on run_photo.py step now
