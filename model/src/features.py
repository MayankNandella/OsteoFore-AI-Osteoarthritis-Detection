"""Pose normalization, resampling, and gait feature engineering."""

from __future__ import annotations

import numpy as np

from config import FEATURE_DIM, SEQUENCE_LENGTH

# MediaPipe pose landmark indices
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def fill_missing_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN frames along time."""
    out = landmarks.copy()
    t, n, c = out.shape
    for j in range(n):
        for k in range(c):
            series = out[:, j, k]
            mask = np.isnan(series)
            if mask.all():
                out[:, j, k] = 0.0
                continue
            if mask.any():
                idx = np.arange(t)
                out[mask, j, k] = np.interp(idx[mask], idx[~mask], series[~mask])
    return out


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Center on hip midpoint and scale by torso length."""
    lm = landmarks.copy()
    hip_mid = (lm[:, LEFT_HIP, :2] + lm[:, RIGHT_HIP, :2]) / 2.0
    shoulder_mid = (lm[:, LEFT_SHOULDER, :2] + lm[:, RIGHT_SHOULDER, :2]) / 2.0
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=1, keepdims=True)
    torso = np.clip(torso, 1e-3, None)
    lm[:, :, :2] = (lm[:, :, :2] - hip_mid[:, None, :]) / torso[:, None, :]
    return lm


def joint_angles(landmarks: np.ndarray) -> np.ndarray:
    """Hip and knee flexion angles for left/right legs."""
    angles = []
    for t in range(landmarks.shape[0]):
        lm = landmarks[t, :, :2]
        left_hip = _angle(lm[LEFT_SHOULDER], lm[LEFT_HIP], lm[LEFT_KNEE])
        right_hip = _angle(lm[RIGHT_SHOULDER], lm[RIGHT_HIP], lm[RIGHT_KNEE])
        left_knee = _angle(lm[LEFT_HIP], lm[LEFT_KNEE], lm[LEFT_ANKLE])
        right_knee = _angle(lm[RIGHT_HIP], lm[RIGHT_KNEE], lm[RIGHT_ANKLE])
        angles.append([left_hip, right_hip, left_knee, right_knee])
    return np.asarray(angles, dtype=np.float32)


def resample_sequence(features: np.ndarray, target_len: int) -> np.ndarray:
    """Resample (T, D) to (target_len, D) with linear interpolation."""
    t, d = features.shape
    if t == target_len:
        return features
    if t < 2:
        return np.tile(features[:1], (target_len, 1))
    src_x = np.linspace(0.0, 1.0, t)
    dst_x = np.linspace(0.0, 1.0, target_len)
    out = np.zeros((target_len, d), dtype=np.float32)
    for j in range(d):
        out[:, j] = np.interp(dst_x, src_x, features[:, j])
    return out


def landmarks_to_features(landmarks: np.ndarray) -> np.ndarray:
    """Convert raw landmarks (T,33,4) to model features (T, FEATURE_DIM)."""
    lm = fill_missing_landmarks(landmarks)
    lm = normalize_landmarks(lm)
    xy = lm[:, :, :2].reshape(lm.shape[0], -1)
    angles = joint_angles(lm)
    vel = np.zeros_like(angles)
    vel[1:] = angles[1:] - angles[:-1]
    return np.concatenate([xy, angles, vel], axis=1).astype(np.float32)


def prepare_video_features(
    landmarks: np.ndarray, sequence_length: int = SEQUENCE_LENGTH
) -> np.ndarray:
    """Full pipeline: clean -> features -> fixed-length sequence."""
    features = landmarks_to_features(landmarks)
    if features.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Expected feature dim {FEATURE_DIM}, got {features.shape[1]}"
        )
    return resample_sequence(features, sequence_length)
