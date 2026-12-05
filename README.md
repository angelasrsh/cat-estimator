# Cat Mood Filter (DIP Final Project)

A classical image-processing pipeline that estimates a cat's mood from its body posture and tail.
It rates the mood on a 1-4 scale: relaxed, alert, annoyed, scared.
YOLOv8n-seg is used only to find the cat. Everything after that is our own image processing:
denoising and CLAHE, an HSV color mask with morphology, shape and tail features, and rule-based classification.
The project includes a live video tracker and a phone check-in app called "Daily Cat".

## Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```
# Single photo or folder -> overlay in outputs/results (--debug saves every stage)
python scripts/run_photo.py data/my_cat/loaf.jpg --debug

# Live tracker: video file or camera (iPhone via Camo/iVCam/Iriun = --source 1)
python scripts/live_tracker.py --source data/videos/kirby_relaxed1.mp4
python scripts/live_tracker.py --source data/videos/kirby_scared1.mp4 --record outputs/kirby_scared1_tracked.mp4 --log outputs/kirby_scared1.csv
python scripts/live_tracker.py --source 1

# Daily Cat app -> open http://<laptop-ip>:5000 on your phone (same Wi-Fi)
python app/app.py
```

## Evaluation
```
python scripts/eval_segmentation.py --method all --limit 200          # IoU/Dice vs Oxford-IIIT Pet trimaps
python scripts/eval_mood.py data/labeled                              # mood accuracy + confusion matrix
python scripts/eval_mood.py data/labeled --knn                        # + kNN/SVM comparison
python scripts/relabel_stats.py data/labeled data/labeled_other       # hand vs. Roboflow label agreement
```

## Demos and tools
```
python scripts/demo_preprocess.py --image data/my_cat/kirby_relaxed1.jpg
python scripts/demo_segment.py --image data/my_cat/kirby.jpg --yolo
python scripts/demo_features.py --dir data/labeled
python scripts/bilateral_compare.py data/my_cat/loaf.jpg
python scripts/hsv_picker.py data/my_cat/loaf.jpg                     # tune HSV range -> catmood/config.py
python scripts/extract_frames.py data/videos/loaf.mp4 --every 15     # video -> JPG frames
python scripts/sample_roboflow.py --total 50                          # balanced orange-cat sample -> data/labeled
python scripts/make_clips.py outputs/tracked_v2 outputs/tracked_clips --seconds 5
```
