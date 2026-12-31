# Osteofore API

Inference API for Osteofore: optional knee X-ray analysis and gait-video OA staging.

The X-ray endpoint loads `model/xray/calibrated_multiclass_hqnn_qsvm_system.pth`
(the same HQNN + QSVM system as `xray/knee-oa-portal`). Override with
`OA_MODEL_PATH` or `OA_XRAY_ROOT` if needed.

## Run locally

The gait endpoint needs this repo's `model/` folder (checkpoint + MediaPipe). The
easiest local setup is a venv next to the model:

```bash
# from Website/
cd model
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart pillow imageio imageio-ffmpeg
cd ..\apps\api
..\..\model\venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
```

Keep `model/checkpoints/gait_oa_classifier.pt` in place. Override with `GAIT_OA_ROOT` or `GAIT_CHECKPOINT` if needed.

## Endpoints

| Method | Path           | Returns |
| ------ | -------------- | ------- |
| GET    | `/health`      | `{"status": "ok", "model_loaded": bool, "gait_model_loaded": bool}` |
| POST   | `/predict`     | `{"probability": float, "kl_grade": int, "confidence": float}` |
| POST   | `/predict-gait`| `{predicted_class, predicted_label, confidence, probabilities, num_frames}` |

`/predict` takes multipart field `image` (PNG, JPEG or WebP, max 12 MB).

`/predict-gait` takes multipart field `video` (MP4, MOV or WebM, max 40 MB). Classes: **EL**, **MD**, **SV**, **NL**.

## Connecting the frontend

On localhost the web app already calls `http://localhost:8000`. Set `ALLOWED_ORIGINS` for other hosts:

```bash
set ALLOWED_ORIGINS=https://your-frontend.vercel.app
```
