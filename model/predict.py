"""
Run OA risk inference on a gait video using the trained pose model.

Run:
    venv\\Scripts\\python predict.py --video samples\\016_NM_02.MOV
    venv\\Scripts\\python predict.py --video path\\to\\walk.MOV --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import torch

from config import CHECKPOINT_PATH, CLASS_LABELS, CLASS_NAMES
from src.features import prepare_video_features
from src.model import build_model
from src.pose_utils import extract_landmarks_from_video


def load_trained_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\nRun train.py first."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    hidden_dim = meta.get("hidden_dim", 128)
    model = build_model(hidden_dim=hidden_dim)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, meta


def predict_video(model, video_path: Path, device: torch.device) -> dict:
    landmarks, fps = extract_landmarks_from_video(video_path)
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
        "fps": fps,
        "num_frames": landmarks.shape[0],
    }


def show_overlay(video_path: Path, prediction: dict) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    title = (
        f"{prediction['predicted_label']} "
        f"({prediction['confidence'] * 100:.1f}%)"
    )
    print("Press any key to close the preview window.")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(
            frame,
            title,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.imshow("OA Gait Prediction", frame)
        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict OA risk from a gait video")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--show", action="store_true", help="Show video with prediction")
    args = parser.parse_args()

    if not args.video.exists():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_trained_model(args.checkpoint, device)
    result = predict_video(model, args.video, device)

    print(f"Video: {args.video}")
    print(f"Frames: {result['num_frames']} @ {result['fps']} fps")
    print(f"Prediction: {result['predicted_label']} ({result['predicted_class']})")
    print(f"Confidence: {result['confidence'] * 100:.1f}%")
    print("Probabilities:")
    for label, prob in result["probabilities"].items():
        print(f"  {label:16s}: {prob * 100:5.1f}%")

    if args.show:
        show_overlay(args.video, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
