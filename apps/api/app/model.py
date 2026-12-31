"""OA X-ray detector: HQNN + QSVM from model/xray (knee-oa-portal)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

WEBSITE_ROOT = Path(__file__).resolve().parents[3]
XRAY_ROOT = Path(os.getenv("OA_XRAY_ROOT", WEBSITE_ROOT / "model" / "xray")).resolve()
if str(XRAY_ROOT) not in sys.path:
    sys.path.insert(0, str(XRAY_ROOT))

DEFAULT_PATHS = [
    Path(os.getenv("OA_MODEL_PATH", "")) if os.getenv("OA_MODEL_PATH") else None,
    XRAY_ROOT / "calibrated_multiclass_hqnn_qsvm_system.pth",
    WEBSITE_ROOT.parent / "xray" / "knee-oa-portal" / "calibrated_multiclass_hqnn_qsvm_system.pth",
]


@dataclass
class Prediction:
    probability: float
    kl_grade: int
    confidence: float


class ModelNotLoaded(RuntimeError):
    pass


class OADetector:
    def __init__(self) -> None:
        self._pipeline = None

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None and self._pipeline.loaded

    def load(self) -> bool:
        from pipeline import KneeOAPipeline

        path = next((p for p in DEFAULT_PATHS if p and p.exists()), None)
        if path is None:
            return False
        pipe = KneeOAPipeline()
        if not pipe.load(path):
            return False
        self._pipeline = pipe
        return True

    def predict(self, raw: bytes) -> Prediction:
        if not self.loaded:
            raise ModelNotLoaded("no X-ray model file loaded")
        out = self._pipeline.predict_bytes(raw)
        return Prediction(
            probability=out["probability"],
            kl_grade=out["kl_grade"],
            confidence=out["confidence"],
        )


detector = OADetector()
