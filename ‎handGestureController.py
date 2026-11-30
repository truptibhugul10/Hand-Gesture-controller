handGestureController.py

Uses webcam + mediapipe to detect hand gestures and control Windows
system functions in real time.

Gestures supported:
  fist              -> mute / unmute
  pinch             -> volume control (continuous)
  peace sign        -> play / pause
  index + swipe     -> next / previous track
  thumb + index     -> screenshot (saved to Desktop)
  thumb + pinky     -> open File Explorer
  4 fingers (hold)  -> lock screen

Press Q to quit.
"""

import os
import sys
import time
import ctypes
import subprocess
from collections import deque

import cv2
import numpy as np
import pyautogui
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

import handDetectorModule as hd


# ── audio setup ───────────────────────────────────────────────────────────────
# pycaw gives direct access to the windows audio endpoint
try:
    _speakers  = AudioUtilities.GetSpeakers()
    _interface = _speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    vol_ctrl   = cast(_interface, POINTER(IAudioEndpointVolume))
    VOL_MIN, VOL_MAX = vol_ctrl.GetVolumeRange()[:2]   # usually -65.25 to 0.0 dB
except Exception as e:
    sys.exit(f"Audio init failed: {e}")


# ── system actions ────────────────────────────────────────────────────────────

def set_volume(pct):
    pct = max(0, min(100, pct))
    # pycaw expects dB, not a 0-100 percentage, so we interpolate
    db = float(np.interp(pct, [0, 100], [VOL_MIN, VOL_MAX]))
    vol_ctrl.SetMasterVolumeLevel(db, None)

def get_volume():
    return int(vol_ctrl.GetMasterVolumeLevelScalar() * 100)

def toggle_mute():
    new_state = not bool(vol_ctrl.GetMute())
    vol_ctrl.SetMute(new_state, None)
    return new_state   # True = now muted

def play_pause():
    pyautogui.press('playpause')

def next_track():
    pyautogui.press('nexttrack')

def prev_track():
    pyautogui.press('prevtrack')

def open_explorer():
    subprocess.Popen('explorer')

def take_screenshot():
    # save to Pictures/Screenshots — create folder if it doesn't exist yet
    save_dir = os.path.join(os.path.expanduser("~"), "Pictures", "Screenshots")
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"screenshot_{int(time.time())}.png")
    pyautogui.screenshot(path)
    print(f"Screenshot saved -> {path}")
    return path

def lock_screen():
    ctypes.windll.user32.LockWorkStation()


# ── cooldown helper ───────────────────────────────────────────────────────────
# without this, a gesture held for 1 second fires the action ~30 times

COOLDOWN = {
    'mute': 1.5,  'play_pause': 1.5,
    'next': 1.2,  'prev': 1.2,
    'explorer': 2.0, 'screenshot': 2.0,
}
_last_fired = {}

def ready(action):
    return time.time() - _last_fired.get(action, 0) >= COOLDOWN.get(action, 1.5)

def fired(action):
    _last_fired[action] = time.time()


# ── hud overlay ───────────────────────────────────────────────────────────────

FONT = cv2.FONT_HERSHEY_SIMPLEX

def draw_hud(img, gesture, vol_pct, msg, muted, lock_prog=0.0):
    h, w = img.shape[:2]

    # translucent top bar showing gesture name and volume
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.6, img, 0.4, 0, img)

    cv2.putText(img, gesture, (12, 36), FONT, 0.7, (200, 255, 0), 2, cv2.LINE_AA)

    # volume bar on the right
    bx, by, bw, bh = w - 175, 15, 130, 13
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (70, 70, 70), -1)
    cv2.rectangle(img, (bx, by), (bx + int(vol_pct / 100 * bw), by + bh),
                  (0, 60, 255) if muted else (0, 200, 80), -1)
    cv2.putText(img, "MUTED" if muted else f"VOL {vol_pct}%",
                (bx, by - 3), FONT, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    # feedback message at the bottom
    if msg:
        tw = cv2.getTextSize(msg, FONT, 0.85, 2)[0][0]
        cv2.putText(img, msg, ((w - tw) // 2, h - 18),
                    FONT, 0.85, (0, 165, 255), 2, cv2.LINE_AA)

    # arc showing lock-screen progress
    if lock_prog > 0:
        cx, cy = w // 2, h // 2
        cv2.ellipse(img, (cx, cy), (60, 60), -90, 0,
                    int(360 * lock_prog), (0, 60, 255), 6, cv2.LINE_AA)
        cv2.putText(img, f"{int(lock_prog * 100)}%",
                    (cx - 20, cy + 8), FONT, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "LOCKING...",
                    (cx - 48, cy + 35), FONT, 0.55, (0, 60, 255), 1, cv2.LINE_AA)

    return img


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Couldn't open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector = hd.HandDetector(max_hands=1)

    muted      = bool(vol_ctrl.GetMute())
    msg        = ""
    msg_expiry = 0.0

    # pinch-volume hysteresis — enter at 45px, exit at 65px
    # prevents flickering in and out of pinch mode at the boundary
    PINCH_ON     = 45
    PINCH_OFF    = 65
    pinch_active = False

    # store recent index finger x-positions to detect swipes
    swipe_buf    = deque(maxlen=18)   # ~0.6 s at 30 fps
    SWIPE_THRESH = 55                 # min pixels of net movement

    # lock screen needs a 2-second hold so it doesn't trigger by accident
    lock_t    = 0.0
    LOCK_HOLD = 2.0

    print("Running — press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)   # mirror so left/right feel natural
        frame = detector.find_hands(frame)
        lm    = detector.find_position(frame)

        gesture   = "No hand detected"
        lock_prog = 0.0

        if len(lm) == 21:
            fingers = detector.get_fingers_up(lm)
            dist, frame, mid = detector.get_distance(lm[4], lm[8], frame)

            # ── pinch -> volume (continuous, no cooldown needed) ──────
            if dist < PINCH_ON or (pinch_active and dist < PINCH_OFF):
                pinch_active = True
                lock_t       = 0.0

                new_vol = int(np.interp(dist, [20, 130], [0, 100]))
                set_volume(new_vol)

                # draw the pinch line + a circle that scales with volume
                x4, y4 = lm[4][1], lm[4][2]
                x8, y8 = lm[8][1], lm[8][2]
                cv2.line(frame,   (x4, y4), (x8, y8), (200, 255, 0), 2)
                cv2.circle(frame, (x4, y4), 10, (200, 255, 0), cv2.FILLED)
                cv2.circle(frame, (x8, y8), 10, (200, 255, 0), cv2.FILLED)
                cv2.circle(frame, mid, int(np.interp(new_vol, [0, 100], [10, 42])), (0, 200, 255), 2)

                gesture = f"Pinch  ->  Volume {new_vol}%"

            else:
                pinch_active = False

                # ── fist -> mute / unmute ─────────────────────────────
                if fingers == [0, 0, 0, 0, 0]:
                    gesture = "Fist — Mute / Unmute"
                    if ready('mute'):
                        muted = toggle_mute()
                        fired('mute')
                        msg = "Muted" if muted else "Unmuted"
                        msg_expiry = time.time() + 2
                    lock_t = 0.0

                # ── peace sign -> play / pause ────────────────────────
                elif fingers == [0, 1, 1, 0, 0]:
                    gesture = "Peace Sign — Play / Pause"
                    if ready('play_pause'):
                        play_pause()
                        fired('play_pause')
                        msg = "Play / Pause"
                        msg_expiry = time.time() + 2
                    lock_t = 0.0

                # ── index only -> swipe for next / prev ───────────────
                elif fingers == [0, 1, 0, 0, 0]:
                    gesture = "Index — Swipe Right / Left"
                    swipe_buf.append(lm[8][1])   # track index tip x

                    if len(swipe_buf) == swipe_buf.maxlen:
                        delta = swipe_buf[-1] - swipe_buf[0]
                        if delta > SWIPE_THRESH and ready('next'):
                            next_track()
                            fired('next')
                            msg = "Next Track"
                            msg_expiry = time.time() + 2
                            swipe_buf.clear()
                        elif delta < -SWIPE_THRESH and ready('prev'):
                            prev_track()
                            fired('prev')
                            msg = "Previous Track"
                            msg_expiry = time.time() + 2
                            swipe_buf.clear()
                    lock_t = 0.0

                # ── l-shape (thumb + index) -> screenshot ─────────────
                elif fingers == [1, 1, 0, 0, 0]:
                    gesture = "L-Shape — Screenshot"
                    if ready('screenshot'):
                        take_screenshot()
                        fired('screenshot')
                        msg = "Screenshot Saved!"
                        msg_expiry = time.time() + 2.5
                    lock_t = 0.0

                # ── call me (thumb + pinky) -> file explorer ──────────
                elif fingers == [1, 0, 0, 0, 1]:
                    gesture = "Call Me — File Explorer"
                    if ready('explorer'):
                        open_explorer()
                        fired('explorer')
                        msg = "Opening File Explorer"
                        msg_expiry = time.time() + 2
                    lock_t = 0.0

                # ── 4 fingers up -> lock screen (hold 2 s) ────────────
                elif fingers == [0, 1, 1, 1, 1]:
                    gesture = "4 Fingers — Hold to Lock Screen"
                    if lock_t == 0.0:
                        lock_t = time.time()
                    elapsed   = time.time() - lock_t
                    lock_prog = min(elapsed / LOCK_HOLD, 1.0)
                    if elapsed >= LOCK_HOLD:
                        lock_screen()
                        lock_t = 0.0

                else:
                    names  = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                    raised = [names[i] for i, v in enumerate(fingers) if v]
                    gesture = ", ".join(raised) + " up" if raised else "Palm"
                    lock_t  = 0.0
                    if fingers != [0, 1, 0, 0, 0]:
                        swipe_buf.clear()

        else:
            swipe_buf.clear()
            lock_t = 0.0

        if time.time() > msg_expiry:
            msg = ""

        frame = draw_hud(frame, gesture, get_volume(), msg, muted, lock_prog)
        cv2.imshow("Hand Gesture Controller  |  Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
