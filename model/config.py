"""Project-wide paths and model constants."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEBSITE_ROOT = ROOT.parent
SIH_ROOT = WEBSITE_ROOT.parent
PROJECT_ROOT = WEBSITE_ROOT

# Raw gait videos live next to the master Website folder (D:\sih\KOA-NM)
VIDEO_DIR = Path(os.getenv("KOA_VIDEO_DIR", SIH_ROOT / "KOA-NM"))

DATA_DIR = ROOT / "data"
POSE_DIR = DATA_DIR / "poses"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "gait_oa_classifier.pt"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
SAMPLES_DIR = ROOT / "samples"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# Class order used by the classifier
CLASS_NAMES = ("EL", "MD", "SV", "NL")
CLASS_LABELS = {
    "EL": "Early Risk",
    "MD": "Moderate Risk",
    "SV": "Severe",
    "NL": "Normal",
}

NUM_CLASSES = len(CLASS_NAMES)
SEQUENCE_LENGTH = 128
FEATURE_DIM = 74  # normalized xy (66) + 4 joint angles + 4 velocities
RANDOM_SEED = 42
VAL_SUBJECT_RATIO = 0.15
TEST_SUBJECT_RATIO = 0.15
SPLIT_PATH = DATA_DIR / "subject_split.json"
