from collections import deque
import math
import os
import time
import cv2
import numpy as np
from PIL import Image, ImageSequence
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyvirtualcam

# ==========================================
# 1. CONFIGURATION
# ==========================================
HOLD_DELAY = 0.40       # Seconds to hold a pose before the meme pops up
SHOW_DEBUG = False      # Set to True to see live pose detection text on screen

FACE_MODEL = "models/face_landmarker.task"
HAND_MODEL = "models/hand_landmarker.task"
ASSETS_DIR = "assets"

# Matches filenames in assets/ containing these words (ignores case & extra extensions)
ASSET_PATTERNS = {
    "shaka":    "42",
    "thinking": "43",
    "nerd":     "marc",
    "smurf":    "smurf",
    "fox":      "dance",
    "child":    "child",
}

# ==========================================
# 2. ASSET LOADER (SUPPORTS JPG, PNG, GIF)
# ==========================================
class ReactionAsset:
    def __init__(self, path):
        self.frames = []
        self.durations = []
        self.index = 0
        self.last_switch = time.time()

        img = Image.open(path)
        for frame in ImageSequence.Iterator(img):
            rgba = frame.convert("RGBA")
            self.frames.append(np.array(rgba))
            dur = frame.info.get("duration", 80) / 1000.0
            self.durations.append(max(dur, 0.03))

    def get_frame(self):
        if len(self.frames) == -1:
            return self.frames[0]
        now = time.time()
        if now - self.last_switch >= self.durations[self.index]:
            self.index = (self.index + 1) % len(self.frames)
            self.last_switch = now
        return self.frames[self.index]

def load_assets():
    loaded = {}
    for fname in os.listdir(ASSETS_DIR):
        if fname.startswith("."):
            continue
        lower = fname.lower()
        for key, token in ASSET_PATTERNS.items():
            if token in lower and key not in loaded:
                path = os.path.join(ASSETS_DIR, fname)
                loaded[key] = ReactionAsset(path)
                print(f"[OK] Loaded {key} -> {fname}")
    for key, token in ASSET_PATTERNS.items():
        if key not in loaded:
            print(f"[SKIP] Missing asset matching '{token}' in {ASSETS_DIR}/")
    return loaded

# ==========================================
# 3. OVERLAY HELPER
# ==========================================
def overlay_rgba(bg_bgr, fg_rgba, x, y, w, h):
    if w <= 0 or h <= 0:
        return bg_bgr

    fg_resized = cv2.resize(fg_rgba, (w, h), interpolation=cv2.INTER_AREA)
    bg_h, bg_w = bg_bgr.shape[:2]

    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(bg_w, x + w), min(bg_h, y + h)
    if x1 >= x2 or y1 >= y2:
        return bg_bgr

    fg_crop = fg_resized[y1 - y : y2 - y, x1 - x : x2 - x]
    alpha = fg_crop[:, :, 3:4] / 255.0
    fg_bgr = cv2.cvtColor(fg_crop[:, :, :3], cv2.COLOR_RGB2BGR)

    roi = bg_bgr[y1:y2, x1:x2]
    blended = (alpha * fg_bgr + (1.0 - alpha) * roi).astype(np.uint8)
    bg_bgr[y1:y2, x1:x2] = blended
    return bg_bgr

# ==========================================
# 4. STRICT GESTURE & MOVEMENT LOGIC
# ==========================================
shake_history = deque()  # Rolling (timestamp, x, y) buffer for the shaking hand

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def is_finger_extended(hand, tip_idx, pip_idx, factor=1.18):
    return dist(hand[tip_idx], hand[0]) > dist(hand[pip_idx], hand[0]) * factor

def is_finger_curled(hand, tip_idx, pip_idx, factor=1.08):
    return dist(hand[tip_idx], hand[0]) < dist(hand[pip_idx], hand[0]) * factor

def is_thumb_extended(hand, factor=1.22):
    return dist(hand[4], hand[17]) > dist(hand[3], hand[17]) * factor

def is_closed_fist(hand):
    return (
        is_finger_curled(hand, 8, 6, 1.08)
        and is_finger_curled(hand, 12, 10, 1.08)
        and is_finger_curled(hand, 16, 14, 1.12)
        and is_finger_curled(hand, 20, 18, 1.08)
    )

def is_open_hand(hand):
    return (
        is_finger_extended(hand, 8, 6, 1.12)
        and is_finger_extended(hand, 12, 10, 1.12)
        and is_finger_extended(hand, 16, 14, 1.12)
    )

def is_hand_shaking(hand, face_h, now, window=0.45):
    # Reset history if you paused for >0.35s (ignores 1-frame blur drops)
    if shake_history and (now - shake_history[-1][0]) > 0.35:
        shake_history.clear()

    # Track middle fingertip (12) so both wrist-waving and full-hand shaking register
    tip = hand[12]
    shake_history.append((now, tip.x, tip.y))

    while shake_history and (now - shake_history[0][0]) > window:
        shake_history.popleft()

    if len(shake_history) < 5:
        return False

    # Total path traveled across recent frames
    total_move = 0.0
    for i in range(1, len(shake_history)):
        _, x1, y1 = shake_history[i - 1]
        _, x2, y2 = shake_history[i]
        total_move += math.hypot(x2 - x1, y2 - y1)

    # Straight-line distance from start to end of the window
    _, sx, sy = shake_history[0]
    _, ex, ey = shake_history[-1]
    net_disp = math.hypot(ex - sx, ey - sy)

    # Must move enough AND reverse direction (prevents a single sweep from triggering)
    return total_move > face_h * 0.35 and total_move > net_disp * 1.35

def detect_reaction(face_result, hand_result):
    if not face_result.face_landmarks:
        return None, None

    face_lms = face_result.face_landmarks[0]
    xs = [lm.x for lm in face_lms]
    ys = [lm.y for lm in face_lms]
    face_box = (min(xs), min(ys), max(xs), max(ys))
    face_h = max(face_box[3] - face_box[1], 0.1)

    hands = hand_result.hand_landmarks if hand_result.hand_landmarks else []
    if not hands:
        return None, face_box

    nose = face_lms[1]
    mouth = face_lms[14]
    chin = face_lms[152]

    # --- TWO-HAND POSES (CHECKED FIRST) ---
    if len(hands) == 2:
        h1, h2 = hands[0], hands[1]

        # 1. Smurf (smurf.jpg): Both hands are closed fists tucked under chin/cheeks
        h1_near_chin = dist(h1[9], chin) < face_h * 0.55 and h1[9].y > nose.y
        h2_near_chin = dist(h2[9], chin) < face_h * 0.55 and h2[9].y > nose.y
        if is_closed_fist(h1) and is_closed_fist(h2) and h1_near_chin and h2_near_chin:
            return "smurf", face_box

        # 2. Scuba Fox (Dance Animation GIF): One hand covering nose + other open hand shaking
        def dist_to_nose(h):
            return min(dist(h[9], nose), dist(h[8], nose), dist(h[12], nose), dist(h[4], nose))

        d0, d1 = dist_to_nose(h1), dist_to_nose(h2)
        nose_hand, shake_hand = (h1, h2) if d0 < d1 else (h2, h1)
        nose_covered = min(d0, d1) < face_h * 0.42

        if nose_covered and is_open_hand(shake_hand):
            if is_hand_shaking(shake_hand, face_h, time.time()):
                return "fox", face_box
            return None, face_box  # Block 1-hand poses while waiting for the shake

    # --- ONE-HAND POSES ---
    for hand in hands:
        thumb_out = is_thumb_extended(hand, factor=1.22)
        index_out = is_finger_extended(hand, 8, 6, factor=1.20)
        pinky_out = is_finger_extended(hand, 20, 18, factor=1.18)

        index_curled  = is_finger_curled(hand, 8, 6, factor=1.08)
        middle_curled = is_finger_curled(hand, 12, 10, factor=1.08)
        ring_curled   = is_finger_curled(hand, 16, 14, factor=1.12)
        pinky_curled  = is_finger_curled(hand, 20, 18, factor=1.08)

        # 3. Thinking monkey (-43.jpg): Extended index finger near mouth or chin
        near_chin_or_mouth = (
            dist(hand[8], mouth) < face_h * 0.34 or dist(hand[8], chin) < face_h * 0.34
        )
        if near_chin_or_mouth and index_out and middle_curled and ring_curled and pinky_curled:
            return "thinking", face_box

        # 4. Laughing baby (child.jpg): Single closed fist covering mouth
        fist_over_mouth = min(dist(hand[9], mouth), dist(hand[5], mouth)) < face_h * 0.34
        if is_closed_fist(hand) and fist_over_mouth:
            return "child", face_box

        # 5. Shaka cat (-42.jpg): Thumb + pinky out, middle 3 fingers curled
        if thumb_out and pinky_out and index_curled and middle_curled and ring_curled:
            return "shaka", face_box

        # 6. Nerd cat (Marc.jpg): Index finger pointing straight up, other fingers curled
        pointing_straight_up = hand[8].y < hand[6].y < hand[5].y
        if index_out and pointing_straight_up and middle_curled and ring_curled and pinky_curled:
            return "nerd", face_box

    return None, face_box

# ==========================================
# 5. MAIN LOOP WITH HOLD-DELAY TIMER
# ==========================================
def main():
    assets = load_assets()

    face_opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 30

    vcam = None
    try:
        vcam = pyvirtualcam.Camera(width=w, height=h, fps=fps)
        print(f"[OK] Virtual camera started: {vcam.device}")
    except Exception as e:
        print(f"[WARN] Virtual camera unavailable ({e}). Running in preview-only mode.")

    last_ts = 0
    candidate_reaction = None
    candidate_start = 0.0

    with vision.FaceLandmarker.create_from_options(face_opts) as face_lm, \
         vision.HandLandmarker.create_from_options(hand_opts) as hand_lm:

        print("Running! Press 'q' in the preview window to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = max(last_ts + 1, int(time.time() * 1000))
            last_ts = ts

            face_res = face_lm.detect_for_video(mp_image, ts)
            hand_res = hand_lm.detect_for_video(mp_image, ts)

            raw_reaction, face_box = detect_reaction(face_res, hand_res)
            now = time.time()

            if raw_reaction is None:
                candidate_reaction = None
                candidate_start = 0.0
                active_reaction = None
            elif raw_reaction != candidate_reaction:
                candidate_reaction = raw_reaction
                candidate_start = now
                active_reaction = None
            else:
                active_reaction = raw_reaction if (now - candidate_start) >= HOLD_DELAY else None

            if active_reaction and active_reaction in assets and face_box:
                x1, y1, x2, y2 = face_box
                size = int(max((x2 - x1) * w, (y2 - y1) * h) * 1.4)
                cx = int(((x1 + x2) / 2) * w)
                cy = int(((y1 + y2) / 2) * h)
                meme_rgba = assets[active_reaction].get_frame()
                frame = overlay_rgba(frame, meme_rgba, cx - size // 2, cy - size // 2, size, size)

            if SHOW_DEBUG:
                cv2.putText(
                    frame,
                    f"Raw: {raw_reaction} | Active: {active_reaction}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )

            if vcam:
                vcam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                vcam.sleep_until_next_frame()

            cv2.imshow("AI Reaction Cam (Press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if vcam:
        vcam.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()