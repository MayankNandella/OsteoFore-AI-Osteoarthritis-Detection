"""Gait-video OA classifier wrapping gait-oa-pose checkpoints."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

WEBSITE_ROOT = Path(__file__).resolve().parents[3]
GAIT_ROOT = Path(os.getenv("GAIT_OA_ROOT", WEBSITE_ROOT / "model")).resolve()
if str(GAIT_ROOT) not in sys.path:
    sys.path.insert(0, str(GAIT_ROOT))

from config import CHECKPOINT_PATH, CLASS_LABELS, CLASS_NAMES  # noqa: E402
from live_predict import predict_from_landmarks as _predict_lm  # noqa: E402
from predict import load_trained_model  # noqa: E402
from src.pose_utils import ensure_pose_model, extract_landmarks_from_video  # noqa: E402

import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

MAX_FRAMES = 360
MIN_POSE_FRAMES = 20


def _predict_from_landmarks(model, landmarks, device):
    return _predict_lm(model, landmarks, device)


def _decode_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if cap.isOpened():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    if frames:
        return frames, float(fps if fps >= 1 else 25.0)

    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError(f"Could not decode video: {path}") from exc

    reader = imageio.get_reader(str(path))
    meta = reader.get_meta_data()
    fps = float(meta.get("fps") or 25.0)
    frames = []
    for im in reader:
        if im.ndim == 2:
            bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        else:
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        frames.append(bgr)
    reader.close()
    if not frames:
        raise RuntimeError(f"Could not decode video: {path}")
    return frames, fps if fps >= 1 else 25.0


def _stride_frames(frames: list[np.ndarray], fps: float) -> tuple[list[np.ndarray], float]:
    if len(frames) <= MAX_FRAMES:
        return frames, fps
    step = int(np.ceil(len(frames) / MAX_FRAMES))
    kept = frames[::step]
    return kept, fps / step


def extract_landmarks_from_frames(frames: list[np.ndarray], fps: float) -> np.ndarray:
    model_path = ensure_pose_model()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    out: list[np.ndarray] = []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame_idx, frame in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000.0 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                arr = np.array(
                    [[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32
                )
            else:
                arr = np.full((33, 4), np.nan, dtype=np.float32)
            out.append(arr)
    if not out:
        raise RuntimeError("No frames in video")
    return np.stack(out, axis=0)


class GaitDetector:
    def __init__(self) -> None:
        self._model = None
        self._device = torch.device("cpu")
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        ckpt = Path(os.getenv("GAIT_CHECKPOINT", CHECKPOINT_PATH))
        if not ckpt.exists():
            return False
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._model, _ = load_trained_model(ckpt, self._device)
            ensure_pose_model()
            return True
        except Exception:
            self._model = None
            return False

    def predict_video_bytes(self, raw: bytes, suffix: str) -> dict:
        if not self.loaded:
            raise RuntimeError("gait model not loaded")

        suffix = suffix if suffix.startswith(".") else f".{suffix}"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(raw)
        tmp.close()
        path = Path(tmp.name)
        try:
            with self._lock:
                try:
                    landmarks, fps = extract_landmarks_from_video(path)
                    used_fps = float(fps if fps and fps >= 1 else 25.0)
                except RuntimeError:
                    frames, fps = _decode_frames(path)
                    frames, fps = _stride_frames(frames, fps)
                    landmarks = extract_landmarks_from_frames(frames, fps)
                    used_fps = fps

                if landmarks.shape[0] > MAX_FRAMES:
                    step = int(np.ceil(landmarks.shape[0] / MAX_FRAMES))
                    landmarks = landmarks[::step]
                    used_fps = used_fps / step

                pose_ok = int(np.isfinite(landmarks[:, 0, 0]).sum()) if landmarks.size else 0
                if landmarks.shape[0] < MIN_POSE_FRAMES or pose_ok < MIN_POSE_FRAMES:
                    raise RuntimeError(
                        "not enough pose frames; use a side-view walk with the full body visible"
                    )
                result = _predict_from_landmarks(self._model, landmarks, self._device)
                result["fps"] = used_fps
                result["num_frames"] = int(landmarks.shape[0])
                # API uses class codes EL/MD/SV/NL as probability keys
                code_probs = {}
                name_to_code = {CLASS_LABELS[n]: n for n in CLASS_NAMES}
                for label, prob in result["probabilities"].items():
                    code_probs[name_to_code.get(label, label)] = float(prob)
                result["probabilities"] = {
                    name: float(code_probs.get(name, 0.0)) for name in CLASS_NAMES
                }
                return result
        finally:
            path.unlink(missing_ok=True)


gait_detector = GaitDetector()
