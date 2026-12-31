"""Osteofore inference API.

Contract used by the frontend:
  GET  /health        -> {"status": "ok", "model_loaded": bool, "gait_model_loaded": bool}
  POST /predict       -> {"probability": float, "kl_grade": int, "confidence": float}
  POST /predict-gait  -> gait OA class + confidence from a walking video
"""

from __future__ import annotations

import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .gait import gait_detector
from .model import ModelNotLoaded, detector

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_GAIT_BYTES = 40 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}
ALLOWED_VIDEO_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "video/x-msvideo",
    "video/avi",
    "application/octet-stream",
}
VIDEO_SUFFIXES = {".mp4": ".mp4", ".mov": ".mov", ".webm": ".webm", ".avi": ".avi"}

# Comma separated list of allowed origins, for example:
#   ALLOWED_ORIGINS=https://osteofore.vercel.app,http://localhost:3000
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
DEFAULT_ORIGINS = [
    "http://localhost:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

app = FastAPI(title="Osteofore inference API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or DEFAULT_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gait_model_loaded: bool = False


class PredictResponse(BaseModel):
    probability: float
    kl_grade: int
    confidence: float


class GaitPredictResponse(BaseModel):
    predicted_class: str
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    num_frames: int
    fps: float | None = None


def _video_suffix(upload: UploadFile) -> str:
    name = (upload.filename or "walk.webm").lower()
    for ext, suffix in VIDEO_SUFFIXES.items():
        if name.endswith(ext):
            return suffix
    ctype = (upload.content_type or "").lower()
    if "mp4" in ctype:
        return ".mp4"
    if "quicktime" in ctype:
        return ".mov"
    if "webm" in ctype:
        return ".webm"
    if "avi" in ctype:
        return ".avi"
    return ".webm"


@app.on_event("startup")
def startup() -> None:
    detector.load()
    gait_detector.load()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=detector.loaded,
        gait_model_loaded=gait_detector.loaded,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(image: UploadFile = File(...)) -> PredictResponse:
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported content type: {image.content_type}")

    raw = await image.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image exceeds 12 MB")

    try:
        result = detector.predict(raw)
    except ModelNotLoaded as exc:
        raise HTTPException(503, f"model unavailable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, "inference failed") from exc

    return PredictResponse(
        probability=result.probability,
        kl_grade=result.kl_grade,
        confidence=result.confidence,
    )


@app.post("/predict-gait", response_model=GaitPredictResponse)
async def predict_gait(video: UploadFile = File(...)) -> GaitPredictResponse:
    ctype = (video.content_type or "").lower()
    name = (video.filename or "").lower()
    type_ok = ctype in ALLOWED_VIDEO_TYPES or ctype.startswith("video/")
    name_ok = any(name.endswith(ext) for ext in VIDEO_SUFFIXES)
    if ctype and not type_ok and not name_ok:
        raise HTTPException(415, f"unsupported content type: {video.content_type}")

    raw = await video.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    if len(raw) > MAX_GAIT_BYTES:
        raise HTTPException(413, "video exceeds 40 MB")

    if not gait_detector.loaded:
        raise HTTPException(
            503,
            "gait model unavailable: place gait_oa_classifier.pt in gait-oa-pose/checkpoints",
        )

    try:
        result = gait_detector.predict_video_bytes(raw, _video_suffix(video))
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, "gait inference failed") from exc

    return GaitPredictResponse(
        predicted_class=result["predicted_class"],
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        num_frames=result["num_frames"],
        fps=result.get("fps"),
    )
