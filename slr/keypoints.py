"""Converts video to numbers. MediaPipe Holistic -> keypoint arrays. One clip has (frames, 543, 3) float16: MediaPipe's normalised x, y (0-1 of the image width/height) and relative z,
NaN where a part was not detected.
"""
import os

import numpy as np
import mediapipe as mp
import cv2
from .layout import N_FACE, N_HAND, N_POSE, N_RAW, LH0, RH0

# (attribute on a Holistic result, number of points), in our storage order
PARTS_RAW = [("face_landmarks", N_FACE), ("left_hand_landmarks", N_HAND),
             ("pose_landmarks", N_POSE), ("right_hand_landmarks", N_HAND)]


def landmarks_to_array(lms, n):
    "One MediaPipe landmark list -> (n, 3); all NaN if the part was not detected."
    if lms is None or not len(lms.landmark):
        return np.full((n, 3), np.nan, dtype=np.float32)
    
    a = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32)
    if len(a) != n: # keep the first n
        a = a[:n] if len(a) > n else np.vstack([a, np.full((n - len(a), 3), np.nan, np.float32)])
    return a


def frame_543(res):
    "A Holistic result (object with the four landmark attributes, or a dict with the same keys) -> (543, 3)."
    get = res.get if isinstance(res, dict) else (lambda k: getattr(res, k, None))
    return np.concatenate([landmarks_to_array(get(k), n) for k, n in PARTS_RAW])


def make_holistic():
    "The tracker used for every dataset and for the demo (same settings everywhere)."
    return mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1, refine_face_landmarks=False, smooth_landmarks=True)


def video_to_array(path, holistic):
    "Run the tracker over every frame of a video to get (frames, 543, 3), or None if no frame was read."
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(frame_543(holistic.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    cap.release()
    return np.stack(frames).astype(np.float16) if frames else None #stacks into frames, 543, 3


def hand_fraction(arr):
    "Share of frames where at least one hand was detected."
    return float((~np.isnan(arr[:, LH0, 0]) | ~np.isnan(arr[:, RH0, 0])).mean())


def save_atomic(arr, dst):
    "Write via a temporary file so a half-written .npy never looks finished (makes runs resumable)."
    tmp = str(dst) + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, dst)


assert sum(n for _, n in PARTS_RAW) == N_RAW
