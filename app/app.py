"""Daily Cat: once-a-day cat check-in journal (Wordle-style daily ritual).
Run:   python app/app.py      then on your iPhone (same Wi-Fi): http://<laptop-ip>:5000
       (find the IP with `ipconfig`; allow Python through Windows Firewall when asked)"""
import calendar, datetime as dt, json, os, sys
import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, url_for

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from catmood import config as C  # noqa: E402
from catmood.visualize import overlay  # noqa: E402

APP_DIR = os.path.dirname(os.path.abspath(__file__))
JOURNAL = os.path.join(APP_DIR, "journal.json")
ENTRY_DIR = os.path.join(APP_DIR, "static", "entries")
os.makedirs(ENTRY_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024   # reject uploads over 20 MB
app.config["TEMPLATES_AUTO_RELOAD"] = True             # pick up page edits without the debugger

# Demo friends feed (hardcoded for now; a real version would load friends' journals from a server).
FRIENDS = [{
    "name": "Professor Bovik", "owner": "@bovik_and_co", "img": "friends/bovik.jpg", "mood": "relaxed",
    "confidence": 1.0, "when": "today, 9:14 am",
    "reasons": ["sitting upright, settled (h/w 1.21)", "legs tucked under (leg_fill 0.70)",
                "compact, settled body (solidity 0.96)"],
}]
FEATURE_KEYS = ("height_norm", "solidity", "tail_angle_deg", "pupil_size")
_pipe = None


def pipeline():
    global _pipe
    if _pipe is None:  # load YOLO once, on the first check-in
        from catmood import CatMoodPipeline
        _pipe = CatMoodPipeline(live=False)
    return _pipe


def load():
    return json.load(open(JOURNAL)) if os.path.exists(JOURNAL) else {}


def save(j):
    json.dump(j, open(JOURNAL, "w"), indent=2)


def streak(j, today):
    d, n = today, 0
    if d.isoformat() not in j:          # streak survives until you miss a whole day
        d -= dt.timedelta(days=1)
    while d.isoformat() in j:
        n += 1; d -= dt.timedelta(days=1)
    return n


def share_text(j, today):
    days = [today - dt.timedelta(days=i) for i in range(6, -1, -1)]
    row = "".join(C.MOOD_EMOJI[j[d.isoformat()]["mood"]] if d.isoformat() in j else "⬜" for d in days)
    return f"My Daily Cat 😹 {today:%b %d}\n{row}\n🔥 {streak(j, today)}-day streak"


@app.route("/")
def index():
    j, today = load(), dt.date.today()
    weeks = calendar.Calendar(firstweekday=6).monthdatescalendar(today.year, today.month)
    return render_template("index.html", j=j, today=today, weeks=weeks, entry=j.get(today.isoformat()),
                           streak=streak(j, today), share=share_text(j, today), colors=C.MOOD_COLORS_BGR,
                           friends=FRIENDS)


@app.route("/checkin", methods=["POST"])
def checkin():
    f = request.files.get("photo")
    if not f:
        return redirect(url_for("index"))
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    # optional backdating (to seed the journal with family photos)
    day = request.form.get("date") or dt.date.today().isoformat()
    r = pipeline().run(img)
    fname = f"{day}.jpg"
    cv2.imwrite(os.path.join(ENTRY_DIR, fname), overlay(r["image"], {**r, "reasons": []}))  # reasons shown on the page
    j = load()
    feats = r.get("features", {})
    j[day] = {"mood": r["mood"], "confidence": round(float(r["confidence"]), 2), "reasons": r["reasons"],
              "img": fname, "note": request.form.get("note", ""),
              "feats": {k: round(float(feats[k]), 2) for k in FEATURE_KEYS if k in feats}}
    # TODO (target): "likes" tags, e.g. j[day]["tags"] = request.form.getlist("tags")
    save(j)
    return redirect(url_for("entry", day=day))


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    """Upload any photo (no daily limit, not saved to the journal) -> photo with mask + mood panel."""
    if request.method == "GET":
        return render_template("analyze.html", r=None, colors=C.MOOD_COLORS_BGR)
    f = request.files.get("photo")
    if not f or not f.filename:
        return redirect(url_for("analyze"))
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return render_template("analyze.html", r=None, colors=C.MOOD_COLORS_BGR,
                               error=f"Could not read {f.filename} (iPhone HEIC? export as JPG).")
    r = pipeline().run(img)
    fname = f"analyze_{dt.datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(os.path.join(ENTRY_DIR, fname), overlay(r["image"], {**r, "reasons": []}))
    mood = C.canonical_mood(r["mood"]) or "unknown"
    feats = r.get("features", {})
    shown = {k: feats[k] for k in ("height_norm", "solidity", "tail_angle_deg", "pupil_size") if k in feats}
    return render_template("analyze.html", colors=C.MOOD_COLORS_BGR, img=fname, name=f.filename,
                           r={"mood": mood, "confidence": float(r["confidence"]), "reasons": r["reasons"],
                              "feats": shown, "ms": r.get("ms", 0), "level": C.MOOD_LEVEL.get(mood)})


@app.route("/note/<day>", methods=["POST"])
def note(day):
    j = load()
    if day not in j:
        return jsonify(ok=False, error="no check-in that day"), 404
    j[day]["note"] = (request.get_json(silent=True) or {}).get("note", "")[:500]
    save(j)
    return jsonify(ok=True)


@app.route("/label/<day>", methods=["POST"])
def relabel(day):
    """User correction from the preview panel. The model's original guess is kept in 'predicted',
    so corrected days can later serve as extra labeled data / an accuracy check."""
    j = load()
    mood = (request.get_json(silent=True) or {}).get("mood")
    if day not in j or mood not in C.LEVEL_MOOD.values():
        return jsonify(ok=False), 400
    j[day].setdefault("predicted", j[day]["mood"])
    j[day]["mood"] = mood
    j[day]["corrected"] = mood != j[day]["predicted"]
    save(j)
    return jsonify(ok=True, predicted=j[day]["predicted"])


@app.route("/entry/<day>")
def entry(day):
    e = load().get(day)
    return render_template("entry.html", day=day, e=e) if e else redirect(url_for("index"))


@app.template_filter("hex")
def bgr_hex(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


if __name__ == "__main__":
    # The debugger lets anyone who can reach the page run code on this laptop, so it is OFF unless
    # you opt in locally:  set CATMOOD_DEBUG=1  (never when the site is shared/tunneled).
    app.run(host="0.0.0.0", port=5000, debug=os.environ.get("CATMOOD_DEBUG") == "1")
