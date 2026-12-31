"""PyTorch dataset for pose sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import CLASS_NAMES, POSE_DIR, SEQUENCE_LENGTH
from src.features import prepare_video_features


class PoseSequenceDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        pose_dir: Path = POSE_DIR,
        sequence_length: int = SEQUENCE_LENGTH,
    ):
        self.samples = samples
        self.pose_dir = pose_dir
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        npz_path = self.pose_dir / sample["pose_file"]
        data = np.load(npz_path)
        landmarks = data["landmarks"]
        features = prepare_video_features(landmarks, self.sequence_length)
        x = torch.from_numpy(features)
        y = torch.tensor(sample["label_idx"], dtype=torch.long)
        return x, y


def load_manifest_rows(manifest_path: Path) -> list[dict]:
    import csv

    rows = []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["label_idx"] = CLASS_NAMES.index(row["label"])
            rows.append(row)
    return rows
