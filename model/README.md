# Gait-Based Knee Osteoarthritis (OA) Risk Assessment

This folder is **`Website/model`** inside the Osteofore master project (website + model together).

Estimate knee osteoarthritis risk from **side-view walking videos** using MediaPipe pose landmarks and a lightweight deep learning classifier.

The model predicts one of four levels:

| Code | Meaning |
|------|---------|
| **NL** | Normal |
| **EL** | Early Risk |
| **MD** | Moderate Risk |
| **SV** | Severe |

You can run inference on a recorded video or live from a laptop webcam.

---

## Project Structure

```text
gait-oa-pose/
├── README.md                 # You are here
├── requirements.txt          # Python dependencies
├── config.py                 # Paths, labels, model hyperparameters
│
├── extract_poses.py          # Step 1: extract poses from gait videos
├── train.py                  # Step 2: train the OA classifier
├── predict.py                # Step 3a: predict from a video file
├── live_predict.py           # Step 3b: predict from live webcam
│
├── src/                      # Core library code
│   ├── pose_utils.py         # MediaPipe pose extraction helpers
│   ├── features.py           # Landmark cleanup + gait features
│   ├── dataset.py            # PyTorch dataset + manifest loader
│   └── model.py              # Bidirectional GRU classifier
│
├── checkpoints/              # Trained model weights (.pt)
├── data/
│   ├── manifest.csv          # Index of pose samples + labels
│   └── poses/                # Extracted landmark sequences (.npz)
├── models/                   # MediaPipe pose model (auto-downloaded)
└── samples/                  # Example videos for quick testing
```

---

## How It Works

1. **Pose extraction** — MediaPipe Pose Landmarker tracks 33 body landmarks per frame.
2. **Feature engineering** — Landmarks are normalized (hip-centered, torso-scaled), then joint angles and angle velocities are computed.
3. **Classification** — A bidirectional GRU reads the fixed-length feature sequence and outputs OA risk probabilities.

---

## Requirements

- Windows / macOS / Linux
- Python **3.10+** recommended
- Webcam (only for live mode)
- Optional: NVIDIA GPU + CUDA for faster training

Raw training videos are expected outside this repo (default path: `../KOA-NM`).  
Inference only needs the included checkpoint + sample videos (or your own clip / webcam).

---

## Setup

```bash
# 1. Go to the project folder
cd gait-oa-pose

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

On first pose run, the MediaPipe model file is downloaded automatically into `models/`.

---

## Quick Start (Inference)

### Predict from a sample video

```bash
# Windows
venv\Scripts\python predict.py --video samples\016_NM_02.MOV

# macOS / Linux
venv/bin/python predict.py --video samples/016_NM_02.MOV
```

Example output:

```text
Prediction: Normal (NL)
Confidence: 99.8%
```

Show the video with an on-screen label:

```bash
venv\Scripts\python predict.py --video samples\016_NM_02.MOV --show
```

Try the severe sample:

```bash
venv\Scripts\python predict.py --video samples\011_KOA_02_SV.MOV
```

### Live webcam assessment

1. Place the laptop so the camera sees your **full body from the side**.
2. Stand sideways (same view as the sample videos).
3. Run:

```bash
venv\Scripts\python live_predict.py
```

4. Press **SPACE**, walk sideways for ~5 seconds.
5. The app displays **EL / MD / SV / Normal** with confidence.
6. Press **R** (or SPACE again) to retry, **Q** to quit.

Useful options:

```bash
venv\Scripts\python live_predict.py --camera 0 --seconds 5
```

---

## Full Pipeline (Train Your Own Model)

### 1. Extract poses from gait videos

Place the KOA gait dataset next to this repo (or pass a custom path):

```text
sih/
├── KOA-NM/          # raw videos (EL / MD / SV / NM folders)
└── gait-oa-pose/    # this project
```

```bash
venv\Scripts\python extract_poses.py
# smoke test on a few videos:
venv\Scripts\python extract_poses.py --limit 5 --video-dir path\to\videos
```

This writes:

- `data/poses/*.npz`
- `data/manifest.csv`

### 2. Train the classifier

```bash
venv\Scripts\python train.py
venv\Scripts\python train.py --epochs 30 --batch-size 16
```

Best weights are saved to `checkpoints/gait_oa_classifier.pt`.

### 3. Run inference

```bash
venv\Scripts\python predict.py --video path\to\walk.MOV
venv\Scripts\python live_predict.py
```

---

## Labels & Tips for Good Predictions

- Capture a **side view** with the full body in frame.
- Walk at a normal pace for a few seconds (live mode defaults to 5s).
- Prefer good lighting and clothing that contrasts with the background.
- This is a **research / screening-style demo**, not a medical diagnosis.

---

## Main Scripts

| Script | Purpose |
|--------|---------|
| `extract_poses.py` | Build pose dataset from videos |
| `train.py` | Train OA risk classifier |
| `predict.py` | Offline video inference |
| `live_predict.py` | Real-time webcam inference |

---

## License / Disclaimer

Intended for educational and research use (e.g. SIH / academic demos).  
Not a clinical diagnostic device. Always consult a qualified clinician for medical decisions.
