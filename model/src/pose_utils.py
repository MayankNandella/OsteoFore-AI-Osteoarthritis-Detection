"""MediaPipe pose extraction and label parsing for gait videos."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import CLASS_NAMES, MODEL_PATH, MODEL_URL

VIDEO_SUFFIXES = {".mov", ".MOV", ".mp4", ".MP4"}
LABEL_RE = re.compile(r"_(EL|MD|SV)(?:_MIR)?$", re.IGNORECASE)


def ensure_pose_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def iter_videos(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in VIDEO_SUFFIXES:
            yield path


def parse_label(video_path: Path) -> str:
    stem = video_path.stem.upper()
    if stem.endswith("_MIR"):
        stem = stem[:-4]
    if "_NM_" in stem or stem.endswith("_NM"):
        return "NL"
    match = LABEL_RE.search(stem)
    if match:
        return match.group(1).upper()
    raise ValueError(f"Cannot infer label from filename: {video_path.name}")


def parse_subject_id(video_path: Path) -> str:
    stem = video_path.stem.upper()
    if stem.endswith("_MIR"):
        stem = stem[:-4]
    parts = stem.split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot infer subject id from filename: {video_path.name}")
    return f"{parts[0]}_{parts[1]}"


def label_to_index(label: str) -> int:
    label = label.upper()
    if label not in CLASS_NAMES:
        raise ValueError(f"Unknown label: {label}")
    return CLASS_NAMES.index(label)


def extract_landmarks_from_video(video_path: Path) -> tuple[np.ndarray, int]:
    """Return landmarks array (T, 33, 4) with x,y,z,visibility and fps."""
    model_path = ensure_pose_model()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    frames: list[np.ndarray] = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000.0 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            frame_idx += 1

            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                arr = np.array(
                    [[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32
                )
            else:
                arr = np.full((33, 4), np.nan, dtype=np.float32)
            frames.append(arr)

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from: {video_path}")

    return np.stack(frames, axis=0), int(round(fps))
