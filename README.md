# Cat Mood Filter (DIP Final Project)

Classical image-processing pipeline that estimates a cat's mood from posture and tail,
with a live phone tracker and a "Daily Cat" check-in app. **Start with `ROADMAP.md`.**

## Quick start (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_photo.py data/my_cat/some_photo.jpg --debug     # one photo -> outputs/
python scripts/live_tracker.py --source 1                          # iPhone via Camo/iVCam/Iriun
python app/app.py                                                  # phone app on http://<laptop-ip>:5000
```
Everything runs from day 1: any stage that's still a TODO is skipped (shown in yellow on the overlay),
and the output improves as you implement each one.

## Structure
```
catmood/                 the pipeline (import as a package)
  config.py              every threshold & option (log changes in decisions.md)
  preprocess.py          TODO  denoise + CLAHE                     (ROADMAP 2.1)
  detect.py              DONE  YOLOv8n-seg, localization only      (2.2)
  segment.py             TODO  HSV color mask, morphology, GrabCut (2.3-2.5)
  features.py            TODO  shape descriptors, tail skeleton    (4.1-4.2)
  motion.py              TODO  tail motion | DONE EMA + mood vote  (4.5)
  classify.py            TODO  rules -> mood + reasons             (4.3)
  visualize.py           DONE  the mood-filter overlay
  debug.py               DONE  saves every stage + a grid image for the video
  pipeline.py            DONE  glues stages, skips unimplemented ones
scripts/
  run_photo.py           photo or folder -> overlay (+ --debug stages)
  live_tracker.py        camera / video file -> live overlay + FPS (+ --record)
  hsv_picker.py          trackbars to find your cat's orange
  extract_frames.py      video -> JPG frames
  eval_segmentation.py   IoU/Dice vs. Oxford trimaps (paper Table I + ablations)
  eval_mood.py           accuracy + confusion matrix, rules vs. kNN/SVM
app/                     Flask "Daily Cat" journal: check-in, calendar, streak, share card
data/                    my_cat/, labeled/<mood>/, videos/, oxford/, roboflow/
decisions.md             design-decision log -> paper Method section
paper/notes.md           which script produces which figure/table
```
