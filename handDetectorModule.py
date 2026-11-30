@@ -0,0 +1,141 @@
"""
handDetectorModule.py

Wrapper around MediaPipe Hand Landmarker (mediapipe >= 1.0.0).
The old mp.solutions.hands API was removed in 1.0.0, so this uses
the newer mediapipe.tasks interface instead.

The model file (~1 MB) is auto-downloaded on first run.
"""

import math
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# model lives next to this file so it works regardless of where you run from
_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(_DIR, "hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# same connections as the old mp.solutions.hands.HAND_CONNECTIONS
_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]


def _ensure_model():
    """Download the hand landmark model on first run if it's not there."""
    if not os.path.exists(MODEL_FILE):
        print("Downloading hand landmark model (first run only, ~1 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print(f"Saved to: {MODEL_FILE}")


class HandDetector:

    # fingertip and PIP joint landmark IDs (mediapipe convention)
    TIP_IDS = [4, 8, 12, 16, 20]
    PIP_IDS = [3, 6, 10, 14, 18]

    def __init__(self, max_hands=1, det_conf=0.75, track_conf=0.75):
        _ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_FILE)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=max_hands,
            min_hand_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
            running_mode=mp_vision.RunningMode.IMAGE
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(opts)
        self._result   = None
        self._h        = 480
        self._w        = 640

    def find_hands(self, img, draw=True):
        self._h, self._w = img.shape[:2]

        # new API needs a mediapipe Image, not a raw numpy array
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )
        self._result = self._detector.detect(mp_img)

        if draw and self._result.hand_landmarks:
            for hand_lms in self._result.hand_landmarks:
                # convert normalised [0,1] coords to pixel positions
                pts = [
                    (int(lm.x * self._w), int(lm.y * self._h))
                    for lm in hand_lms
                ]
                for a, b in _CONNECTIONS:
                    cv2.line(img, pts[a], pts[b], (255, 255, 255), 2)
                for pt in pts:
                    cv2.circle(img, pt, 4, (0, 215, 255), cv2.FILLED)

        return img

    def find_position(self, img, hand_no=0, draw=False):
        # returns [id, x, y] for all 21 landmarks, empty list if no hand
        lm_list = []
        if not (self._result and self._result.hand_landmarks):
            return lm_list
        if hand_no >= len(self._result.hand_landmarks):
            return lm_list

        for idx, lm in enumerate(self._result.hand_landmarks[hand_no]):
            cx, cy = int(lm.x * self._w), int(lm.y * self._h)
            lm_list.append([idx, cx, cy])
            if draw:
                cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        return lm_list

    def get_fingers_up(self, lm_list):
        if len(lm_list) < 21:
            return []

        fingers = []

        # thumb: compare x-positions (image is mirrored, right hand)
        thumb_tip = lm_list[self.TIP_IDS[0]]
        thumb_ip  = lm_list[self.TIP_IDS[0] - 1]
        fingers.append(1 if thumb_tip[1] < thumb_ip[1] else 0)

        # other fingers: tip.y < PIP.y means pointing up
        for i in range(1, 5):
            tip = lm_list[self.TIP_IDS[i]]
            pip = lm_list[self.PIP_IDS[i]]
            fingers.append(1 if tip[2] < pip[2] else 0)

        return fingers

    def get_distance(self, lm_a, lm_b, img=None, draw=False, color=(255, 0, 255)):
        x1, y1 = lm_a[1], lm_a[2]
        x2, y2 = lm_b[1], lm_b[2]
        mid  = ((x1 + x2) // 2, (y1 + y2) // 2)
        dist = math.hypot(x2 - x1, y2 - y1)

        if img is not None and draw:
            cv2.line(img, (x1, y1), (x2, y2), color, 2)
            cv2.circle(img, (x1, y1), 8, color, cv2.FILLED)
            cv2.circle(img, (x2, y2), 8, color, cv2.FILLED)
            cv2.circle(img, mid, 6, (0, 255, 255), cv2.FILLED)

        return dist, img, mid
