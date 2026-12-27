"""
Identity Card Verification Module (supporting check only)
Tracks the person's torso and looks for the ID card inside that area.
Unclear results go to staff review. Nobody is auto-rejected.

Setup:
    pip install -r requirements.txt
    Put a flat, tightly cropped JPG of the card in dataset/id_card/

Usage:
    python id_card_verification.py --image test.jpg
    python id_card_verification.py --image test.jpg --save result.jpg
    python id_card_verification.py --webcam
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
    "full_match_inliers": 25,     # matched points that count as 1.00 confidence
    "verified_threshold": 0.70,
    "unclear_threshold": 0.40,
}
MIN_INLIERS = 8                   # fewer than this is treated as no match


@dataclass
class CardResult:
    card_detected: str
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
    """Finds the torso (where a worn ID card hangs) using MediaPipe Pose."""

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
        """Return the torso box (x1, y1, x2, y2) in pixels, or None."""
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
        return (x1, y1, x2, y2)

    def close(self):
        self.landmarker.close()


# ---------------------------------------------------------------- card matching

class CardMatcher:
    """Matches reference card images against the torso area (SIFT + homography)."""

    def __init__(self, reference_dir: Path):
        self.sift = cv2.SIFT_create(contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.references = []

        paths = sorted(p for p in reference_dir.glob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for path in paths:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Could not read: {path}")
                continue
            scale = 800 / max(img.shape)
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            keypoints, descriptors = self.sift.detectAndCompute(img, None)
            if descriptors is None or len(keypoints) < MIN_INLIERS:
                print(f"Too little detail to use as a reference: {path}")
                continue
            self.references.append((img.shape, keypoints, descriptors))

        if not self.references:
            print(f"No usable card image in {reference_dir}. "
                  "Torso tracking will run, but no card can be verified.")

    def match(self, img_bgr, box):
        """Return (inlier_count, card_corners_in_full_image or None)."""
        if not self.references:
            return 0, None

        x1, y1, x2, y2 = box
        roi = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        scale = min(3.0, max(1.0, 900 / roi.shape[1]))   # enlarge small, distant cards
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        kp_roi, des_roi = self.sift.detectAndCompute(roi, None)
        if des_roi is None or len(des_roi) < 2:
            return 0, None

        best_count, best_corners = 0, None
        for (h, w), kp_ref, des_ref in self.references:
            pairs = self.matcher.knnMatch(des_ref, des_roi, k=2)
            unique = {}                     # one reference point per scene point
            for pair in pairs:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    m = pair[0]
                    if m.trainIdx not in unique or m.distance < unique[m.trainIdx].distance:
                        unique[m.trainIdx] = m
            good = list(unique.values())
            if len(good) < MIN_INLIERS:
                continue

            src = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_roi[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if matrix is None:
                continue
            count = int(mask.sum())
            if count < MIN_INLIERS or count <= best_count:
                continue

            outline = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            corners = cv2.perspectiveTransform(outline, matrix)
            if not plausible_card(corners, w / h, roi.shape):
                continue

            best_count = count
            best_corners = (corners / scale + np.float32([x1, y1])).astype(np.int32)

        return best_count, best_corners


def plausible_card(corners, ref_aspect, roi_shape) -> bool:
    """Reject twisted or wildly sized matches."""
    if not cv2.isContourConvex(corners.astype(np.int32)):
        return False
    area = cv2.contourArea(corners) / (roi_shape[0] * roi_shape[1])
    if not 0.003 <= area <= 0.6:
        return False
    pts = corners.reshape(4, 2)
    top, right, bottom, left = (np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4))
    aspect = (top + bottom) / max(left + right, 1e-6)
    return 0.5 <= aspect / ref_aspect <= 2.0


# ---------------------------------------------------------------- decision

def decide(confidence: float, torso_found: bool, has_reference: bool, config: dict) -> CardResult:
    confidence = round(float(confidence), 2)
    if not has_reference:
        return CardResult("Unknown", 0.0, "STAFF_REVIEW", "No ID card reference image added yet.")
    if not torso_found:
        return CardResult("Unknown", 0.0, "STAFF_REVIEW", "Torso not visible.")
    if confidence >= config["verified_threshold"]:
        return CardResult("Yes", confidence, "VERIFIED", "ID card matched on torso.")
    if confidence >= config["unclear_threshold"]:
        return CardResult("Unknown", confidence, "STAFF_REVIEW",
                          "ID card check unclear (glare, angle or partly covered).")
    return CardResult("No", confidence, "STAFF_REVIEW",
                      "ID card not detected. Referred to staff; not auto-rejected.")


def annotate(img, res: CardResult, box, corners):
    out = img.copy()
    colour = (0, 160, 0) if res.status == "VERIFIED" else (0, 140, 255)
    thick = max(2, out.shape[1] // 400)
    if box is not None:
        cv2.rectangle(out, box[:2], box[2:], colour, thick)
    if corners is not None:
        cv2.polylines(out, [corners], True, (255, 0, 255), thick)

    text = f"ID card: {res.card_detected} | {res.confidence:.2f} | {res.status}"
    size = max(0.5, out.shape[1] / 1100)
    bar = int(45 * size)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), (30, 30, 30), -1)
    cv2.putText(out, text, (8, int(bar * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2)
    return out


def run_image(path: str, save: str, matcher: CardMatcher, config: dict):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read {path}")

    tracker = TorsoTracker()
    box = tracker.find(img)
    tracker.close()

    count, corners = matcher.match(img, box) if box else (0, None)
    conf = min(1.0, count / config["full_match_inliers"])
    res = decide(conf, box is not None, bool(matcher.references), config)
    print(json.dumps(asdict(res), indent=2))

    out = annotate(img, res, box, corners)
    if save:
        cv2.imwrite(save, out)
        print(f"Saved {save}")
    else:
        scale = min(1.0, 900 / out.shape[0])
        cv2.imshow("ID Card Verification", cv2.resize(out, None, fx=scale, fy=scale))
        cv2.waitKey(0)


def run_webcam(camera: int, matcher: CardMatcher, config: dict):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)      # more pixels on the card
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = TorsoTracker(video=True)
    smooth_box = None
    recent = deque(maxlen=15)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        box = tracker.find(frame)
        corners = None
        if box is None:
            smooth_box = None
            recent.clear()                       # don't carry results to the next person
        else:
            new = np.array(box, dtype=float)
            smooth_box = new if smooth_box is None else 0.6 * new + 0.4 * smooth_box
            box = tuple(int(v) for v in smooth_box)
            count, corners = matcher.match(frame, box)
            recent.append(min(1.0, count / config["full_match_inliers"]))

        # Third-best of the recent frames: one lucky frame is not enough,
        # and a few blurry frames do not cancel a good match.
        conf = sorted(recent, reverse=True)[2] if len(recent) >= 3 else 0.0
        res = decide(conf, box is not None, bool(matcher.references), config)

        cv2.imshow("ID Card Verification (q to quit)", annotate(frame, res, box, corners))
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
    args = ap.parse_args()

    if not (args.image or args.webcam):
        ap.print_help()
        return

    config = load_config()
    matcher = CardMatcher(BASE_DIR / config["reference_dir"])

    if args.image:
        run_image(args.image, args.save, matcher, config)
    else:
        run_webcam(args.camera, matcher, config)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
