"""
Live webcam OA gait risk inference.

Stand sideways to the camera (same view as training videos), walk for a few
seconds, then the model predicts Early / Moderate / Severe / Normal.

Run:
    venv\\Scripts\\python live_predict.py
    venv\\Scripts\\python live_predict.py --camera 0 --seconds 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import CHECKPOINT_PATH, CLASS_LABELS, CLASS_NAMES
from predict import load_trained_model
from src.features import prepare_video_features
from src.pose_utils import ensure_pose_model

# Subset of MediaPipe pose connections for a simple skeleton overlay
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


def predict_from_landmarks(model, landmarks: np.ndarray, device: torch.device) -> dict:
    features = prepare_video_features(landmarks)
    x = torch.from_numpy(features).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "predicted_label": CLASS_LABELS[CLASS_NAMES[pred_idx]],
        "confidence": float(probs[pred_idx]),
        "probabilities": {
            CLASS_LABELS[name]: float(probs[i]) for i, name in enumerate(CLASS_NAMES)
        },
        "num_frames": landmarks.shape[0],
    }


def landmarks_to_array(pose_landmarks) -> np.ndarray:
    return np.array(
        [[p.x, p.y, p.z, p.visibility] for p in pose_landmarks],
        dtype=np.float32,
    )


def draw_pose(frame: np.ndarray, pose_landmarks) -> None:
    h, w = frame.shape[:2]
    pts = []
    for p in pose_landmarks:
        pts.append((int(p.x * w), int(p.y * h)))
    for a, b in POSE_EDGES:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], (0, 200, 255), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)


def open_camera(camera: int) -> cv2.VideoCapture:
    """Open webcam in normal landscape mode without Windows Studio Effects.

    On Windows, the default Media Foundation backend often applies Portrait /
    Background Blur. DirectShow (CAP_DSHOW) returns the raw camera feed.
    """
    backends: list[tuple[str, int | None]] = []
    if sys.platform.startswith("win"):
        backends.append(("DirectShow", cv2.CAP_DSHOW))
        backends.append(("Media Foundation", cv2.CAP_MSMF))
    backends.append(("Default", None))

    last_error = ""
    for name, backend in backends:
        cap = (
            cv2.VideoCapture(camera, backend)
            if backend is not None
            else cv2.VideoCapture(camera)
        )
        if not cap.isOpened():
            last_error = f"{name} failed to open camera {camera}"
            continue

        # Request a normal landscape webcam stream
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # Avoid auto portrait / orientation tricks when supported
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            last_error = f"{name} opened but returned no frames"
            continue

        h, w = frame.shape[:2]
        print(f"Camera backend: {name}  |  resolution: {w}x{h}")
        if h > w:
            print(
                "Warning: camera still sent a portrait frame. "
                "In Windows Settings > Bluetooth & devices > Cameras, "
                "turn OFF Background effects / Portrait blur for this camera."
            )
        return cap

    raise RuntimeError(last_error or f"Could not open camera index {camera}")


def ensure_landscape(frame: np.ndarray) -> np.ndarray:
    """If the frame is portrait, rotate to landscape (side-walk view)."""
    h, w = frame.shape[:2]
    if h > w:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def draw_hud(
    frame: np.ndarray,
    status: str,
    progress: float,
    prediction: dict | None,
) -> None:
    h, w = frame.shape[:2]

    # Solid text bar only — no blurred / translucent background overlay
    cv2.rectangle(frame, (0, 0), (w, 96), (20, 20, 20), -1)

    cv2.putText(
        frame, status, (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "SPACE=start/reset walk  |  R=reset  |  Q=quit",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # Progress bar while recording
    bar_x, bar_y, bar_w, bar_h = 16, 78, w - 32, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    fill = int(bar_w * max(0.0, min(1.0, progress)))
    if fill > 0:
        cv2.rectangle(
            frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 100), -1
        )

    if prediction is not None:
        label = prediction["predicted_label"]
        code = prediction["predicted_class"]
        conf = prediction["confidence"] * 100
        color = {
            "NL": (80, 220, 80),
            "EL": (0, 200, 255),
            "MD": (0, 165, 255),
            "SV": (40, 40, 255),
        }.get(code, (255, 255, 255))

        box_h = 150
        cv2.rectangle(frame, (16, h - box_h - 16), (w - 16, h - 16), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"OA Level: {label} ({code})",
            (28, h - box_h + 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Confidence: {conf:.1f}%   Frames: {prediction['num_frames']}",
            (28, h - box_h + 78),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA,
        )
        y = h - box_h + 110
        for name, prob in prediction["probabilities"].items():
            cv2.putText(
                frame,
                f"{name}: {prob * 100:4.1f}%",
                (28, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
            )
            y += 20


def run_live(
    camera: int,
    seconds: float,
    min_frames: int,
    checkpoint: Path,
) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_trained_model(checkpoint, device)

    model_path = ensure_pose_model()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        cap = open_camera(camera)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1:
        fps = 30.0

    print("Live OA gait assessment")
    print("1. Stand sideways to the camera (full body visible)")
    print(f"2. Press SPACE and walk sideways for ~{seconds:.0f}s")
    print("3. Result appears automatically (EL / MD / SV / Normal)")
    print("Press Q to quit.\n")

    state = "idle"  # idle | recording | result
    buffer: list[np.ndarray] = []
    record_start = 0.0
    prediction: dict | None = None
    frame_idx = 0
    timestamp_ms = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read from camera.", file=sys.stderr)
                break

            frame = ensure_landscape(frame)

            # Pose on the raw camera frame (matches training videos; no mirror)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000.0 / fps)
            frame_idx += 1

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            pose_ok = bool(result.pose_landmarks)

            # Mirror only for on-screen preview
            display = cv2.flip(frame, 1)
            if pose_ok:
                # Flip landmark x so skeleton aligns with mirrored preview
                flipped = [
                    type("P", (), {"x": 1.0 - p.x, "y": p.y, "z": p.z, "visibility": p.visibility})()
                    for p in result.pose_landmarks[0]
                ]
                draw_pose(display, flipped)
            frame = display

            progress = 0.0
            status = "Stand sideways. Press SPACE, then walk across the frame."

            if state == "recording":
                elapsed = time.time() - record_start
                progress = elapsed / seconds
                if pose_ok:
                    buffer.append(landmarks_to_array(result.pose_landmarks[0]))
                status = (
                    f"Recording walk... {elapsed:.1f}/{seconds:.0f}s "
                    f"({len(buffer)} pose frames)"
                )

                if elapsed >= seconds and len(buffer) >= min_frames:
                    landmarks = np.stack(buffer, axis=0)
                    prediction = predict_from_landmarks(model, landmarks, device)
                    state = "result"
                    print(
                        f"Prediction: {prediction['predicted_label']} "
                        f"({prediction['predicted_class']}) "
                        f"{prediction['confidence'] * 100:.1f}%"
                    )
                    for label, prob in prediction["probabilities"].items():
                        print(f"  {label:16s}: {prob * 100:5.1f}%")
                elif elapsed >= seconds and len(buffer) < min_frames:
                    status = (
                        f"Not enough pose frames ({len(buffer)}/{min_frames}). "
                        "Press SPACE to retry."
                    )
                    state = "idle"
                    buffer.clear()
                    prediction = None

            elif state == "result" and prediction is not None:
                status = "Done. Press SPACE or R to record another walk."
                progress = 1.0

            draw_hud(frame, status, progress, prediction if state == "result" else None)
            cv2.imshow("Live OA Gait Assessment", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("r"), ord("R")):
                if state in ("idle", "result"):
                    buffer.clear()
                    prediction = None
                    record_start = time.time()
                    state = "recording"
                    print("Recording started — walk sideways now.")
                elif state == "recording" and key == ord(" "):
                    # Allow cancel mid-recording
                    buffer.clear()
                    prediction = None
                    state = "idle"
                    print("Recording cancelled.")

    cap.release()
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Live webcam OA gait prediction")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Walk capture duration in seconds (default 5)",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=60,
        help="Minimum detected pose frames required before predicting",
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    args = parser.parse_args()

    if args.seconds < 2:
        print("--seconds should be at least 2", file=sys.stderr)
        return 1

    return run_live(
        camera=args.camera,
        seconds=args.seconds,
        min_frames=args.min_frames,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    raise SystemExit(main())
