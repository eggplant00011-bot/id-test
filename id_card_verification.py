"""
Identity Card Verification Module (supporting check only)
Checks for the ID card STRAP (lanyard) on the person's chest, so it works even
when the card is flipped, covered or tucked away.
Unclear results go to staff review. Nobody is auto-rejected.

Setup:
    pip install -r requirements.txt
    Put a photo of the lanyard on a plain white background in dataset/id_card/

Usage:
    python id_card_verification.py --image test.jpg
    python id_card_verification.py --image test.jpg --save result.jpg
    python id_card_verification.py --webcam
    python id_card_verification.py --webcam --mask    (show strap-coloured pixels)
"""

import argparse
import json
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "id_card_config.json"
MODEL_FILE = BASE_DIR / "pose_landmarker_lite.task"   # downloaded on first run
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

DEFAULT_CONFIG = {
    "reference_dir": "dataset/id_card",
    "strap_hsv": None,            # [[h,s,v],[h,s,v]] to override the learned colour
    "verified_threshold": 0.70,
    "unclear_threshold": 0.40,
}


@dataclass
class CardResult:
    strap_detected: str
    confidence: float
    status: str
    reason: str
    note: str = "Supporting verification only. Unclear results go to staff review."


def load_config() -> dict:
    config = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        config.update(json.loads(CONFIG_FILE.read_text()))
    return config


# ---------------------------------------------------------------- torso tracking

class TorsoTracker:
    """Finds the torso (where the strap hangs) using MediaPipe Pose."""

    def __init__(self, video: bool = False):
        if not MODEL_FILE.exists():
            print("Downloading pose model (first run only)...")
            tmp = MODEL_FILE.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.replace(MODEL_FILE)

        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.video = video
        self.start = time.monotonic()
        self.last_ms = -1

    def find(self, img_bgr):
        """Return (box, shoulders) in pixels, or None.

        box = (x1, y1, x2, y2); shoulders = (centre_x, y, width).
        """
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.video:
            ms = max(self.last_ms + 1, int((time.monotonic() - self.start) * 1000))
            self.last_ms = ms
            result = self.landmarker.detect_for_video(frame, ms)
        else:
            result = self.landmarker.detect(frame)

        if not result.pose_landmarks:
            return None
        lm = result.pose_landmarks[0]

        shoulders = [lm[11], lm[12]]
        hips = [lm[23], lm[24]]
        if min(p.visibility for p in shoulders) < 0.5:
            return None

        xs = [p.x * w for p in shoulders]
        shoulder_y = sum(p.y for p in shoulders) / 2 * h
        shoulder_w = abs(xs[0] - xs[1])

        # Webcams often cut off the hips, so estimate them from shoulder width.
        if min(p.visibility for p in hips) >= 0.5 and max(p.y for p in hips) <= 1.0:
            hip_y = sum(p.y for p in hips) / 2 * h
            xs += [p.x * w for p in hips]
        else:
            hip_y = shoulder_y + 1.4 * shoulder_w

        x1 = int(max(0, min(xs) - 0.10 * shoulder_w))
        x2 = int(min(w, max(xs) + 0.10 * shoulder_w))
        y1 = int(max(0, shoulder_y - 0.10 * shoulder_w))
        y2 = int(min(h, hip_y + 0.15 * (hip_y - shoulder_y)))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None
        return (x1, y1, x2, y2), ((xs[0] + xs[1]) / 2, shoulder_y, shoulder_w)

    def close(self):
        self.landmarker.close()


# ---------------------------------------------------------------- strap colour

def learn_strap_colour(reference_dir: Path):
    """Learn the strap's HSV range from lanyard photos on a white background."""
    samples = []
    for path in sorted(reference_dir.glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(path))
        if img is None:
            print(f"Could not read: {path}")
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        foreground = (hsv[..., 1] > 60) | (hsv[..., 2] < 180)    # not white
        rows = np.where(foreground.any(axis=1))[0]
        if rows.size == 0:
            continue
        # The upper half of the lanyard is strap only (the card hangs below).
        half = (rows[0] + rows[-1]) // 2
        pixels = hsv[:half][foreground[:half]]
        pixels = pixels[(pixels[:, 1] > 60) & (pixels[:, 2] > 20)]  # skip lettering
        if len(pixels):
            samples.append(pixels)

    if not samples:
        return None
    h, s, v = np.median(np.concatenate(samples), axis=0)
    # Wide in saturation and brightness to cope with indoor lighting.
    lower = [max(0, int(h) - 12), max(60, int(s) - 130), 25]
    upper = [min(179, int(h) + 12), 255, min(255, int(v) + 100)]
    return [lower, upper]


# ---------------------------------------------------------------- strap detection

def fit_side(points, slope_sign, tolerance, mask, x_off, y_off):
    """Best straight strap line x = a*y + b through (y, x) points (RANSAC)."""
    best_rows, best_line = 0, None
    if len(points) < 2:
        return best_rows, best_line
    pts = np.array(points, dtype=float)
    rng = np.random.default_rng(0)
    for _ in range(200):
        (y1, x1), (y2, x2) = pts[rng.choice(len(pts), 2, replace=False)]
        if abs(y2 - y1) < 3 * tolerance:
            continue
        a = (x2 - x1) / (y2 - y1)
        if not 0.05 <= a * slope_sign <= 1.2:        # must slope towards the middle
            continue
        b = x1 - a * y1
        inliers = pts[np.abs(pts[:, 1] - (a * pts[:, 0] + b)) <= tolerance]
        rows = len(np.unique(inliers[:, 0]))
        if rows > best_rows:
            # A real strap is unbroken: most of the line must be strap colour.
            ys = np.arange(inliers[:, 0].min(), inliers[:, 0].max() + 1)
            xs = a * ys + b - x_off
            cols = np.clip(xs.round().astype(int), 0, mask.shape[1] - 1)
            if np.mean(mask[(ys - y_off).astype(int), cols] > 0) < 0.7:
                continue
            best_rows, best_line = rows, (a, b, inliers[:, 0].min(), inliers[:, 0].max())
    return best_rows, best_line


def find_strap(img_bgr, torso, hsv_range):
    """Return (confidence, lines, mask_info, clothing_too_similar)."""
    _, (cx, sy, sw) = torso
    H, W = img_bgr.shape[:2]
    x1, x2 = int(max(0, cx - 0.45 * sw)), int(min(W, cx + 0.45 * sw))
    y1, y2 = int(max(0, sy - 0.15 * sw)), int(min(H, sy + 0.85 * sw))
    if x2 - x1 < 40 or y2 - y1 < 40:
        return 0.0, [], None, False

    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_range[0]), np.array(hsv_range[1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    info = (mask, x1, y1)
    if mask.mean() / 255 > 0.35:          # clothing hides a strap of this colour
        return 0.0, [], info, True

    # In sampled rows, keep only runs that are as thin as a strap.
    narrowest, widest = max(2, 0.012 * sw), 0.16 * sw
    rows = np.linspace(0, mask.shape[0] - 1, 48).astype(int)
    left, right = [], []
    for row in rows:
        edges = np.diff(np.concatenate(([0], mask[row] > 0, [0])).astype(np.int8))
        for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if narrowest <= end - start <= widest:
                x = x1 + (start + end) / 2
                if x < cx + 0.08 * sw:
                    left.append((y1 + row, x))
                if x > cx - 0.08 * sw:
                    right.append((y1 + row, x))

    tolerance = max(3, 0.035 * sw)
    sides = [fit_side(left, 1, tolerance, mask, x1, y1),
             fit_side(right, -1, tolerance, mask, x1, y1)]

    # The two sides must be a sensible distance apart at the top, or keep only one.
    if sides[0][1] and sides[1][1]:
        a1, b1 = sides[0][1][:2]
        a2, b2 = sides[1][1][:2]
        top = max(sides[0][1][2], sides[1][1][2])
        gap = (a2 * top + b2) - (a1 * top + b1)
        if not 0.08 * sw <= gap <= 0.8 * sw:
            weaker = 0 if sides[0][0] < sides[1][0] else 1
            sides[weaker] = (0, None)

    # A side is complete when it shows in 40% of rows; under 15% is noise.
    scores, lines = [], []
    for count, line in sides:
        fraction = count / len(rows)
        if line is None or fraction < 0.15:
            scores.append(0.0)
            continue
        scores.append(min(1.0, fraction / 0.40))
        a, b, top, bottom = line
        lines.append(((int(a * top + b), int(top)), (int(a * bottom + b), int(bottom))))
    return sum(scores) / 2, lines, info, False


# ---------------------------------------------------------------- decision

def decide(confidence: float, torso_found: bool, has_reference: bool,
           too_similar: bool, config: dict) -> CardResult:
    confidence = round(float(confidence), 2)
    if not has_reference:
        return CardResult("Unknown", 0.0, "STAFF_REVIEW", "No lanyard reference image added yet.")
    if not torso_found:
        return CardResult("Unknown", 0.0, "STAFF_REVIEW", "Torso not visible.")
    if too_similar:
        return CardResult("Unknown", 0.0, "STAFF_REVIEW",
                          "Clothing is too close to the strap colour.")
    if confidence >= config["verified_threshold"]:
        return CardResult("Yes", confidence, "VERIFIED", "ID strap found on chest.")
    if confidence >= config["unclear_threshold"]:
        return CardResult("Unknown", confidence, "STAFF_REVIEW",
                          "Only part of the strap is visible.")
    return CardResult("No", confidence, "STAFF_REVIEW",
                      "ID strap not detected. Referred to staff; not auto-rejected.")


def annotate(img, res: CardResult, torso, lines, info, show_mask: bool):
    out = img.copy()
    colour = (0, 160, 0) if res.status == "VERIFIED" else (0, 140, 255)
    thick = max(2, out.shape[1] // 400)
    if show_mask and info is not None:
        mask, x, y = info
        out[y:y + mask.shape[0], x:x + mask.shape[1]][mask > 0] = (0, 255, 255)
    if torso is not None:
        cv2.rectangle(out, torso[0][:2], torso[0][2:], colour, thick)
    for start, end in lines:
        cv2.line(out, start, end, (255, 0, 255), thick)

    text = f"ID strap: {res.strap_detected} | {res.confidence:.2f} | {res.status}"
    size = max(0.5, out.shape[1] / 1100)
    bar = int(45 * size)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), (30, 30, 30), -1)
    cv2.putText(out, text, (8, int(bar * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2)
    return out


def check_frame(img, tracker, hsv_range):
    torso = tracker.find(img)
    if torso is None or hsv_range is None:
        return torso, 0.0, [], None, False
    return (torso, *find_strap(img, torso, hsv_range))


def run_image(path: str, save: str, show_mask: bool, hsv_range, config: dict):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read {path}")

    tracker = TorsoTracker()
    torso, conf, lines, info, similar = check_frame(img, tracker, hsv_range)
    tracker.close()

    res = decide(conf, torso is not None, hsv_range is not None, similar, config)
    print(json.dumps(asdict(res), indent=2))

    out = annotate(img, res, torso, lines, info, show_mask)
    if save:
        cv2.imwrite(save, out)
        print(f"Saved {save}")
    else:
        scale = min(1.0, 900 / out.shape[0])
        cv2.imshow("ID Card Verification", cv2.resize(out, None, fx=scale, fy=scale))
        cv2.waitKey(0)


def run_webcam(camera: int, show_mask: bool, hsv_range, config: dict):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)      # more pixels on the strap
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = TorsoTracker(video=True)
    recent = deque(maxlen=15)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        torso, conf, lines, info, similar = check_frame(frame, tracker, hsv_range)
        if torso is None:
            recent.clear()                       # don't carry results to the next person
        else:
            recent.append(conf)

        # Median of recent frames, so one odd frame cannot decide the result.
        steady = float(np.median(recent)) if len(recent) >= 5 else 0.0
        res = decide(steady, torso is not None, hsv_range is not None, similar, config)

        cv2.imshow("ID Card Verification (q to quit)",
                   annotate(frame, res, torso, lines, info, show_mask))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    tracker.close()


def main():
    ap = argparse.ArgumentParser(description="ID card verification (supporting check)")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--image", help="path to an image to verify")
    source.add_argument("--webcam", action="store_true", help="run on live webcam")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--save", help="with --image: save the result instead of showing it")
    ap.add_argument("--mask", action="store_true", help="highlight strap-coloured pixels")
    args = ap.parse_args()

    if not (args.image or args.webcam):
        ap.print_help()
        return

    config = load_config()
    hsv_range = config["strap_hsv"] or learn_strap_colour(BASE_DIR / config["reference_dir"])
    print(f"Strap colour range (HSV): {hsv_range}")

    if args.image:
        run_image(args.image, args.save, args.mask, hsv_range, config)
    else:
        run_webcam(args.camera, args.mask, hsv_range, config)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
