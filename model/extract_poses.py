"""
Extract MediaPipe pose landmarks from KOA-PD-NM videos into a trainable dataset.

Each video is saved as a .npz file under data/poses/ and indexed in data/manifest.csv.

Run:
    venv\\Scripts\\python extract_poses.py
    venv\\Scripts\\python extract_poses.py --limit 5   # smoke test
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from tqdm import tqdm

from config import DATA_DIR, MANIFEST_PATH, POSE_DIR, VIDEO_DIR
from src.features import prepare_video_features
from src.pose_utils import (
    extract_landmarks_from_video,
    iter_videos,
    label_to_index,
    parse_label,
    parse_subject_id,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract pose landmarks from gait videos")
    parser.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    parser.add_argument("--output-dir", type=Path, default=POSE_DIR)
    parser.add_argument("--limit", type=int, default=0, help="Process only N videos (0=all)")
    args = parser.parse_args()

    if not args.video_dir.is_dir():
        print(f"Video directory not found: {args.video_dir}", file=sys.stderr)
        return 1

    videos = list(iter_videos(args.video_dir))
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        print(f"No videos found under {args.video_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    failed = []

    print(f"Source: {args.video_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Processing {len(videos)} videos...")

    for video_path in tqdm(videos, desc="Extracting poses"):
        rel = video_path.relative_to(args.video_dir)
        out_name = rel.with_suffix(".npz").as_posix().replace("/", "__")
        out_path = args.output_dir / out_name

        if out_path.exists():
            try:
                data = np.load(out_path, allow_pickle=False)
                label = str(data["label"])
                subject_id = str(data["subject_id"])
                manifest_rows.append(
                    {
                        "pose_file": out_name,
                        "video_path": str(rel.as_posix()),
                        "subject_id": subject_id,
                        "label": label,
                        "label_idx": label_to_index(label),
                        "num_frames": int(data["landmarks"].shape[0]),
                        "fps": int(data["fps"]),
                    }
                )
                continue
            except Exception:
                pass

        try:
            label = parse_label(video_path)
            subject_id = parse_subject_id(video_path)
            landmarks, fps = extract_landmarks_from_video(video_path)
            features = prepare_video_features(landmarks)

            np.savez_compressed(
                out_path,
                landmarks=landmarks,
                features=features,
                label=label,
                label_idx=label_to_index(label),
                subject_id=subject_id,
                fps=fps,
                source_video=str(video_path),
            )

            manifest_rows.append(
                {
                    "pose_file": out_name,
                    "video_path": str(rel.as_posix()),
                    "subject_id": subject_id,
                    "label": label,
                    "label_idx": label_to_index(label),
                    "num_frames": landmarks.shape[0],
                    "fps": fps,
                }
            )
        except Exception as exc:
            failed.append((str(rel), str(exc)))

    fieldnames = [
        "pose_file",
        "video_path",
        "subject_id",
        "label",
        "label_idx",
        "num_frames",
        "fps",
    ]
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print()
    print(f"Saved {len(manifest_rows)} pose files to {args.output_dir}")
    print(f"Manifest: {MANIFEST_PATH}")
    if failed:
        print(f"Failed ({len(failed)}):")
        for path, err in failed[:10]:
            print(f"  - {path}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
