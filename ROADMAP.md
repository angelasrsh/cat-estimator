# Cat Mood Filter: Step-by-Step Roadmap

Work top to bottom. Each step has **Implement** (where in the code), **Search** (phrases to google or YouTube),
**Docs** (official references) and **Test** (how you know it works).
Log every design choice in `decisions.md` as you go. That file becomes your IEEE paper's Method section.

> Links are to official docs. If one ever 404s, search its title on docs.opencv.org.
> For videos, paste the "Search" phrase into YouTube. Short tutorials from the last 1–2 years are best.

---

## PHASE 0: Downloads & setup (do on home Wi-Fi, before the flight)

### 0.1 Python environment
- Install Python 3.11 (python.org) and VS Code.
- In this folder: `python -m venv .venv` → `.venv\Scripts\activate` → `pip install -r requirements.txt`
- **Test:** `python -c "import cv2, skimage, sklearn, ultralytics, flask; print(cv2.__version__)"`

### 0.2 Cache the YOLO model
- `python -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"` downloads the weights (~7 MB) now, while you're online.
- **Docs:** https://docs.ultralytics.com/tasks/segment/

### 0.3 Datasets
- **Oxford-IIIT Pet** (images + trimaps, ~800 MB): https://www.robots.ox.ac.uk/~vgg/data/pets/
  Extract so you have `data/oxford/images/` and `data/oxford/annotations/trimaps/`.
  Cat images start with an UPPERCASE letter (e.g. `Abyssinian_1.jpg`).
- **Cat emotion images** (Roboflow, export as "Folder Structure" classification):
  https://universe.roboflow.com/cat-emotion-classification/cat-emotions-cgrxv → put in `data/roboflow/`.
  Check the license and skim label quality.

### 0.4 iPhone as a webcam on Windows
- Continuity Camera is Mac-only, so use a phone app + Windows client: **Camo**, **iVCam**, or **Iriun**. Install both halves.
- **Search:** "iPhone as webcam Windows Camo setup", "iVCam iPhone Windows OpenCV"
- **Test:** `python scripts/live_tracker.py --source 0` (try 1, 2 if 0 is your laptop cam).
- **Fallback:** record on the phone and use `--source data/videos/clip.mp4`. Same code.

### 0.5 Copy today's footage
- Photos → `data/my_cat/` (later sorted into `data/labeled/<mood>/`). Videos → `data/videos/`.

---

## PHASE 1: Look at your data (plane)

### 1.1 Label your photos
- Make folders `data/labeled/relaxed/`, `friendly/`, `alert/`, `playful/`, `irritated/`, `scared/` and drag photos in.
- Keep ~20% in a separate `data/heldout/` you never tune on.

### 1.2 Pull frames from video
- **Implement:** already done, `scripts/extract_frames.py`
- **Run:** `python scripts/extract_frames.py data/videos/loaf.mp4 --every 15`

### 1.3 Find your cat's orange in HSV
- **Implement:** already done, `scripts/hsv_picker.py` (trackbars)
- **Search:** "OpenCV HSV color range trackbar", "HSV vs RGB color segmentation"
- **Docs:** https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
- **Test:** find H/S/V ranges where the cat is white and the background is black. Write them in `config.py`.
  Try a wood-floor photo too, and note what breaks (paper material!).

---

## PHASE 2: Still-photo pipeline (Mon)

### 2.1 Preprocessing → `catmood/preprocess.py`
- Implement: `denoise()` (bilateral / Gaussian / median) and `enhance_contrast()` (CLAHE on L of Lab).
- **Search:** "bilateral filter vs gaussian blur", "CLAHE Lab color opencv python"
- **Docs:** https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html
  · https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
- **Test:** `python scripts/run_photo.py data/my_cat/x.jpg --debug` → look at `outputs/debug/` stage images.

### 2.2 Detection (done for you) → `catmood/detect.py`
- YOLOv8n-seg, COCO class 15 = cat. Used **only** to localize.
- **Docs:** https://docs.ultralytics.com/modes/predict/
- **Test:** debug image `02_detect` shows a box on your cat.

### 2.3 Color segmentation → `catmood/segment.py :: color_mask()`
- `cv2.cvtColor(BGR2HSV)` → `cv2.inRange()` with your config ranges, restricted to the YOLO box.
- **Search:** "cv2.inRange HSV mask object"
- **Test:** mask covers the orange fur; the belly and tail rings are probably holes. That's fine, 2.4 fixes it.

### 2.4 Morphological cleanup → `segment.py :: refine_mask()`
- Closing → hole fill (flood fill or `findContours` + fill) → opening → keep the largest connected component.
- **Search:** "opencv morphological closing opening", "fill holes binary mask opencv", "connectedComponentsWithStats largest"
- **Docs:** https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- **Test:** one solid blob, no specks. Try 3 kernel sizes and log which is best in `decisions.md`.

### 2.5 GrabCut refinement → `segment.py :: grabcut_refine()`
- Seed with `GC_PR_BGD` everywhere, `GC_PR_FGD` in the box, `GC_FGD` where the color mask is confident.
- **Search:** "opencv grabcut with mask initialization python"
- **Docs:** https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html
- **Test:** cleaner edges than 2.4 on hard backgrounds. Time it, because it will be too slow for live (good for the paper).

### 2.6 Evaluate segmentation (harness done) → `scripts/eval_segmentation.py`
- Implements IoU/Dice vs. Oxford trimaps. **Run:** `python scripts/eval_segmentation.py --method all --limit 200`
- **Search:** "intersection over union segmentation metric", "dice coefficient"
- **Test:** you get a table of methods vs. mean IoU. That's your first paper table.

---

## PHASE 3: Live tracker v0 (Mon evening, the priority goal)

### 3.1 Run it
- Already done: `scripts/live_tracker.py` (video loop, FPS, overlay, screenshot on `s`).
- **Docs:** https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html
- **Run:** `python scripts/live_tracker.py --source 1 --detect-every 3`
- **Test:** box + mask follow your cat in a recorded video at a usable FPS. **Screen-record this right away.**

---

## PHASE 4: Features + mood (Tue)

### 4.1 Body shape → `catmood/features.py :: shape_features()`
- `findContours`, `convexHull`, area / hull area (solidity), circularity, `fitEllipse`, `boundingRect` aspect ratio, `HuMoments`.
- **Docs:** https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html
  · https://docs.opencv.org/4.x/d1/d32/tutorial_py_contour_properties.html
- **Test:** print the features for a loaf vs. a stretched photo. The numbers should clearly differ.

### 4.2 Tail → `features.py :: tail_features()`
- Distance transform → thin regions (relative to max thickness, since his tail is bushy) → `skimage.morphology.skeletonize`
  → longest branch leaving the body → angle + tip height vs. centroid.
- **Search:** "skeletonize binary image python skimage", "distance transform opencv thickness", "skeleton branch pruning python"
- **Docs:** https://scikit-image.org/docs/stable/auto_examples/edges/plot_skeleton.html
  · https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html (distance transform usage)
- **Test:** draw the detected tail in color on the debug image; check 10 photos by eye.

### 4.3 Rule classifier → `catmood/classify.py :: classify()` (your call, see the TODO)
- **Test:** `python scripts/eval_mood.py data/labeled` → accuracy + `outputs/confusion_matrix.png`

### 4.4 Learned baseline → `eval_mood.py --knn`
- **Docs:** https://scikit-learn.org/stable/modules/neighbors.html · https://scikit-learn.org/stable/modules/svm.html
- **Test:** compare rules vs. kNN accuracy and log it.

### 4.5 Live mood + smoothing + tail motion → `catmood/motion.py`
- EMA + majority vote are done. Implement `tail_motion_energy()` with `cv2.absdiff` or `cv2.calcOpticalFlowFarneback` on the tail ROI.
- **Search:** "opencv frame differencing motion detection", "farneback optical flow python"
- **Docs:** https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
- **Test:** the swish clip → "irritated"; the loaf clip stays "relaxed" without flicker.

### 4.6 (Optional) Ears → Shi-Tomasi corners in the head region
- **Docs:** https://docs.opencv.org/4.x/d4/d8c/tutorial_py_shi_tomasi.html

---

## PHASE 5: Daily Cat app (Wed)

### 5.1 Run the skeleton
- `python app/app.py` → on your iPhone (same Wi-Fi) open `http://<laptop-ip>:5000`
  (find the IP with `ipconfig`; allow Python through Windows Firewall when asked).
- **Docs:** https://flask.palletsprojects.com/en/stable/quickstart/
  · https://flask.palletsprojects.com/en/stable/patterns/fileuploads/
  · https://developer.mozilla.org/en-US/docs/Web/HTML/Attributes/capture
- **Search:** "flask upload image mobile camera", "Safari add to home screen web app"
- **Test:** take a photo on the phone → the mood image appears → the calendar square fills in → the streak updates.

### 5.2 Polish
- Mood colors, share text (done in the skeleton), seed entries from your family's photos.

---

## PHASE 6: Video (Thu–Fri)
- `scripts/` debug grids (`--debug` saves `outputs/debug/grid.png`) → "how it works" visuals.
- Screen record: Windows **Win+Alt+R** (Xbox Game Bar) or OBS Studio. iPhone: Control Center screen recording.
- Edit: DaVinci Resolve (free) or CapCut.

## PHASE 7: IEEE paper (after the video)
- Template: Overleaf → search "IEEE Conference Template".
- Method = `decisions.md`; Experiments = outputs of `eval_segmentation.py` + `eval_mood.py` + live FPS.
