"""Knee physio prototype (laptop webcam). Not a medical device.

  python physio_app.py run --exercise squat
  python physio_app.py run --exercise knee_ext
  python physio_app.py record --person P1 --label good
  python physio_app.py record --person P1 --label shallow
  python physio_app.py train
  python physio_app.py progress
"""
import argparse
import csv
import math
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
POSE_FILE = HERE / "pose_landmarker_lite.task"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
REPS_CSV = HERE / "squat_reps.csv"
SESSIONS_CSV = HERE / "sessions.csv"
MODEL_FILE = HERE / "squat_model.joblib"

# PLACEHOLDERS: ask your physiotherapist to confirm every number below.
# Knee angle: 180 = straight leg, smaller = more bent.
EXERCISES = {
    # a rep starts below `start`, ends above `end`; it counts if min angle <= target
    "squat": {"start": 150, "end": 160, "target": 100},
    # a rep starts above `start`, ends below `end`; it counts if max angle >= target
    "knee_ext": {"start": 120, "end": 110, "target": 160},
}
PAIN_STOP = 7  # pain score (0-10) at which the app says stop
PAIN_RISE = 2  # increase during a session that triggers the same message

FEATURES = ["min_knee", "min_hip", "max_trunk_lean", "duration"]
# shoulder, hip, knee, ankle (MediaPipe indices); all four also exist in PoseNet
SIDES = {"left": (11, 23, 25, 27), "right": (12, 24, 26, 28)}


def angle(a, b, c):
    """Angle at point b in degrees, from 2D pixel points."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))
    return math.degrees(math.acos(cos))


def measure(shoulder, hip, knee, ankle):
    lean = math.degrees(math.atan2(abs(shoulder[0] - hip[0]), hip[1] - shoulder[1]))
    return {"knee": angle(hip, knee, ankle),
            "hip": angle(shoulder, hip, knee),
            "lean": abs(lean)}


class RepCounter:
    def __init__(self, exercise):
        self.name = exercise
        self.cfg = EXERCISES[exercise]
        self.frames = []

    def update(self, m, now):
        """Return a finished rep (dict) or None."""
        k, c = m["knee"], self.cfg
        squat = self.name == "squat"
        if not self.frames:
            if (k < c["start"]) if squat else (k > c["start"]):
                self.frames = [(now, m)]
            return None
        self.frames.append((now, m))
        if not ((k > c["end"]) if squat else (k < c["end"])):
            return None
        frames, self.frames = self.frames, []
        duration = frames[-1][0] - frames[0][0]
        if duration < 0.8:  # tracking jitter, not a real rep
            return None
        knees = [f["knee"] for _, f in frames]
        best = min(knees) if squat else max(knees)
        reached = best <= c["target"] if squat else best >= c["target"]
        return {"min_knee": min(knees),
                "min_hip": min(f["hip"] for _, f in frames),
                "max_trunk_lean": max(f["lean"] for _, f in frames),
                "duration": duration, "best_knee": best, "reached": reached}


def append_row(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def ask_pain(question):
    while True:
        s = input(f"{question} (0 = no pain, 10 = worst): ").strip()
        if s.isdigit() and 0 <= int(s) <= 10:
            return int(s)
        print("Please type a whole number from 0 to 10.")


def camera_loop(exercise, on_rep, camera=0):
    """Show the webcam, count reps, call on_rep(rep) -> feedback text. Q quits."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    if not POSE_FILE.exists():
        print("Downloading pose model (first run only)...")
        urllib.request.urlretrieve(POSE_URL, POSE_FILE)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=POSE_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera.")
    counter = RepCounter(exercise)
    message = "Stand or sit SIDEWAYS, whole body in view. Press Q to finish."
    start = time.monotonic()
    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            now = time.monotonic() - start
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = detector.detect_for_video(image, int(now * 1000))
            status = "Body not fully visible"
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                ids = max(SIDES.values(), key=lambda s: sum(lm[i].visibility for i in s))
                if min(lm[i].visibility for i in ids) > 0.5:
                    pts = [(lm[i].x * w, lm[i].y * h) for i in ids]
                    for a, b in zip(pts, pts[1:]):
                        cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                                 (0, 255, 255), 4)
                    m = measure(*pts)
                    status = f"Knee {m['knee']:.0f} deg"
                    rep = counter.update(m, now)
                    if rep:
                        message = on_rep(rep)
                else:
                    counter.frames = []  # drop a half-seen rep
            else:
                counter.frames = []
            for i, text in enumerate((status, message)):
                cv2.putText(frame, text, (10, 30 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)
            cv2.imshow("Physio prototype", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


def run(args):
    before = ask_pain("Pain before exercise")
    if before >= PAIN_STOP:
        print("Do not exercise now. Please contact your physiotherapist.")
        return
    model = None
    if args.exercise == "squat" and MODEL_FILE.exists():
        import joblib
        model = joblib.load(MODEL_FILE)
    reps = []

    def on_rep(rep):
        if model is not None:
            label = model.predict([[rep[k] for k in FEATURES]])[0]
            good = label == "good" and rep["reached"]
            text = "Good rep!" if good else (
                f"Check form: {label}" if label != "good" else "Not deep enough")
        else:
            good = rep["reached"]
            text = "Target reached!" if good else "Target not reached"
        reps.append((good, rep["best_knee"]))
        return f"{text}  ({sum(g for g, _ in reps)}/{len(reps)})"

    camera_loop(args.exercise, on_rep, args.camera)
    after = ask_pain("Pain after exercise")
    best = [b for _, b in reps]
    pick = min if args.exercise == "squat" else max
    append_row(SESSIONS_CSV, {
        "time": datetime.now().isoformat(timespec="seconds"),
        "exercise": args.exercise,
        "good_reps": sum(g for g, _ in reps), "total_reps": len(reps),
        "best_knee": round(pick(best), 1) if best else "",
        "pain_before": before, "pain_after": after})
    if after >= PAIN_STOP or after - before >= PAIN_RISE:
        print("Your pain is high or has increased. Stop for now and contact your physiotherapist.")
    else:
        print("Session saved.")


def record(args):
    def on_rep(rep):
        append_row(REPS_CSV, {"person": args.person, "label": args.label,
                              **{k: round(rep[k], 2) for k in FEATURES}})
        return f"Saved rep: {args.label}"

    camera_loop("squat", on_rep, args.camera)


def train(args):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    if not REPS_CSV.exists():
        raise SystemExit("No data yet. Use the record command first.")
    with REPS_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = [[float(r[k]) for k in FEATURES] for r in rows]
    y = [r["label"] for r in rows]
    people = [r["person"] for r in rows]
    if len(set(y)) < 2:
        raise SystemExit("Need at least 2 different labels.")
    model = RandomForestClassifier(n_estimators=100, random_state=0,
                                   class_weight="balanced")
    if len(set(people)) >= 2:
        # test on a person the model has never seen
        pred = cross_val_predict(model, X, y, groups=people, cv=LeaveOneGroupOut())
        print("Leave-one-person-out results:")
        print(classification_report(y, pred, zero_division=0))
    else:
        print("Only 1 person: cannot test on unseen people. Do not report an accuracy.")
    joblib.dump(model.fit(X, y), MODEL_FILE)
    print(f"Model saved to {MODEL_FILE.name} ({len(rows)} reps).")


def progress(args):
    if not SESSIONS_CSV.exists():
        print("No sessions yet.")
        return
    with SESSIONS_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for name in EXERCISES:
        s = [r for r in rows if r["exercise"] == name and r["best_knee"]]
        if not s:
            continue
        first, last = s[0], s[-1]
        print(f"\n{name}: {len(s)} sessions")
        for key in ("good_reps", "best_knee", "pain_after"):
            print(f"  {key}: first {first[key]} -> latest {last[key]}")


def main():
    p = argparse.ArgumentParser(description="Knee physio prototype")
    p.add_argument("--camera", type=int, default=0)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exercise", choices=EXERCISES, default="squat")
    r.set_defaults(func=run)
    c = sub.add_parser("record")
    c.add_argument("--person", required=True)
    c.add_argument("--label", required=True, help="e.g. good, shallow, lean_forward")
    c.set_defaults(func=record)
    sub.add_parser("train").set_defaults(func=train)
    sub.add_parser("progress").set_defaults(func=progress)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
