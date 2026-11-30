@@ -0,0 +1,80 @@
# Hand Gesture Controller (Windows)

Control your laptop with hand gestures using just your webcam — no extra hardware needed.

I built this because I kept reaching for the keyboard while watching videos fullscreen. Using MediaPipe for hand tracking, it maps specific gestures to system actions like volume, media keys, screenshots, and more.

---

## Gestures

| Gesture | Action |
|---|---|
| ✊ Fist | Mute / Unmute |
| 🤏 Pinch (thumb + index close) | Volume control |
| ✌️ Peace sign | Play / Pause |
| ☝️ Index finger — swipe right | Next track |
| ☝️ Index finger — swipe left | Previous track |
| 👆 L-shape (thumb + index up) | Screenshot |
| 🤙 Call Me (thumb + pinky) | Open File Explorer |
| 🖐️ 4 fingers up — hold 2 sec | Lock screen |

---

## Setup

Tested on Windows 10/11, Python 3.9+, mediapipe 1.0.0.

```bash
git clone https://github.com/agam-katiyar/Hand_Gesture_Controller.git
cd Hand_Gesture_Controller
pip install -r requirements.txt
python handGestureController.py
```

On first run, it will automatically download the MediaPipe hand landmark model (~1 MB). After that it works fully offline.

Stand about 40–60 cm from the camera in decent lighting. Press **Q** to exit.

---

## How it works

MediaPipe gives 21 hand landmarks per frame. Finger state (up/down) is determined by comparing the y-coordinate of each fingertip against its PIP joint — if the tip is above the joint in image space, the finger is up.

For pinch detection, I measure the Euclidean distance between the thumb and index fingertips and map it to volume. There's a small hysteresis window (enter at 45px, exit at 65px) to avoid flickering.

Swipe detection stores the last ~18 frames of index finger x-position and checks net horizontal movement. Every gesture action has a cooldown timer so it doesn't fire repeatedly while you're holding the pose.

The lock screen gesture needs a 2-second hold — added that so it doesn't trigger by accident.

---

## Files

```
Hand_Gesture_Controller/
├── handGestureController.py   # main script — gesture logic + system calls
├── handDetectorModule.py      # HandDetector class wrapping MediaPipe Hands
├── requirements.txt
└── README.md
```

---

## Requirements

- Windows 10 or 11
- Python 3.7+
- A webcam (built-in or USB)

```
opencv-python
mediapipe
pycaw
pyautogui
comtypes
numpy
```

> `pycaw` and the screen lock API are Windows-only, so this won't run on macOS or Linux.
