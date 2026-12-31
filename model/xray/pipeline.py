"""Hybrid HQNN + QSVM knee OA pipeline (same architecture as xray/knee-oa-portal)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

N_QUBITS, Q_LAYERS = 4, 2
CLASS_NAMES = [
    "KL-0 (Normal)",
    "KL-1 (Doubtful)",
    "KL-2 (Mild)",
    "KL-3 (Moderate)",
    "KL-4 (Severe)",
]
CLINICAL_DESCRIPTIONS = {
    0: "Normal — Normal joint anatomy, no osteophytes, normal space",
    1: "Doubtful — Doubtful joint space narrowing, possible osteophytic lipping",
    2: "Mild / Minimal — Definite osteophytes, possible joint space narrowing",
    3: "Moderate — Multiple moderate osteophytes, definite joint space narrowing, some sclerosis",
    4: "Severe — Large osteophytes, marked joint space narrowing, severe sclerosis, bone deformity",
}


def apply_ry(state: np.ndarray, n: int, wire: int, theta: float) -> np.ndarray:
    c = float(np.cos(theta / 2.0))
    s = float(np.sin(theta / 2.0))
    bit = 1 << (n - 1 - wire)
    out = np.zeros_like(state)
    for i in range(state.shape[0]):
        if i & bit:
            continue
        j = i | bit
        a, b = state[i], state[j]
        out[i] = c * a - s * b
        out[j] = s * a + c * b
    return out


def apply_cnot(state: np.ndarray, n: int, control: int, target: int) -> np.ndarray:
    cbit = 1 << (n - 1 - control)
    tbit = 1 << (n - 1 - target)
    out = np.empty_like(state)
    for i in range(state.shape[0]):
        if i & cbit:
            out[i ^ tbit] = state[i]
        else:
            out[i] = state[i]
    return out


def expval_z(state: np.ndarray, n: int, wire: int) -> float:
    bit = 1 << (n - 1 - wire)
    acc = 0.0
    for i, amp in enumerate(state):
        p = float(np.real(amp * np.conj(amp)))
        acc += p if (i & bit) == 0 else -p
    return acc


def quantum_features(angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """4-qubit VQC matching the PennyLane circuit in knee-oa-portal/main.py."""
    batch = np.asarray(angles, dtype=np.float64)
    if batch.ndim == 1:
        batch = batch[None, :]
    w = np.asarray(weights, dtype=np.float64)
    outs = []
    for row in batch:
        state = np.zeros(2 ** N_QUBITS, dtype=np.complex128)
        state[0] = 1.0 + 0.0j
        for i in range(N_QUBITS):
            state = apply_ry(state, N_QUBITS, i, float(row[i]))
        for layer in range(Q_LAYERS):
            for i in range(N_QUBITS):
                state = apply_cnot(state, N_QUBITS, i, (i + 1) % N_QUBITS)
            for i in range(N_QUBITS):
                state = apply_ry(state, N_QUBITS, i, float(w[layer, i]))
        outs.append([expval_z(state, N_QUBITS, i) for i in range(N_QUBITS)])
    return np.asarray(outs, dtype=np.float32)


class HQNN_FeatureLearner(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.bottleneck = nn.Sequential(
            nn.Linear(512, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, N_QUBITS),
            nn.Tanh(),
        )
        self.q_weights = nn.Parameter(torch.randn(Q_LAYERS, N_QUBITS))
        self.classifier = nn.Linear(N_QUBITS, 5)

    def bottleneck_angles(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.bottleneck(feat)

    def forward_quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        angles = self.bottleneck_angles(x) * (np.pi / 2.0)
        q_np = quantum_features(angles.detach().cpu().numpy(), self.q_weights.detach().cpu().numpy())
        return torch.from_numpy(q_np).to(dtype=x.dtype, device=x.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_quantum_features(x))


class HQNNAngles(nn.Module):
    def __init__(self, model: HQNN_FeatureLearner):
        super().__init__()
        self.backbone = model.backbone
        self.bottleneck = model.bottleneck

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(self.backbone(x))


class CLAHETransform:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def apply_cv(self, img_pil: Image.Image) -> np.ndarray:
        img_np = np.array(img_pil)
        if img_np.ndim == 2:
            enhanced = self.clahe.apply(img_np)
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def __call__(self, img_pil: Image.Image) -> Image.Image:
        return Image.fromarray(self.apply_cv(img_pil))


def get_quantum_states(X: np.ndarray) -> np.ndarray:
    thetas = X * (np.pi / 2.0)
    cos_half = np.cos(thetas / 2.0)
    sin_half = np.sin(thetas / 2.0)
    qubit_states = np.stack([cos_half, sin_half], axis=-1)
    states = qubit_states[:, 0, :]
    for i in range(1, N_QUBITS):
        states = np.einsum("ni,nj->nij", states, qubit_states[:, i, :]).reshape(len(X), -1)
    return states


def _sigmoid_predict(decision: float, a: float, b: float) -> float:
    f = decision * a + b
    if f >= 0:
        return float(np.exp(-f) / (1.0 + np.exp(-f)))
    return float(1.0 / (1.0 + np.exp(f)))


def _multiclass_probability(r: list[list[float]]) -> np.ndarray:
    k = len(r)
    p = np.full(k, 1.0 / k, dtype=np.float64)
    q = np.zeros((k, k), dtype=np.float64)
    for t in range(k):
        for j in range(t):
            q[t, t] += r[j][t] * r[j][t]
            q[t, j] = q[j, t]
        for j in range(t + 1, k):
            q[t, t] += r[j][t] * r[j][t]
            q[t, j] = -r[j][t] * r[t][j]
    max_iter = max(100, k)
    eps = 0.005 / k
    qp = np.zeros(k, dtype=np.float64)
    for _ in range(max_iter):
        qp = q @ p
        pqp = float(p @ qp)
        if max(abs(qp[t] - pqp) for t in range(k)) < eps:
            break
        for t in range(k):
            diff = (-qp[t] + pqp) / q[t, t]
            p[t] += diff
            pqp = (pqp + diff * (diff * q[t, t] + 2 * qp[t])) / (1 + diff) / (1 + diff)
            for j in range(k):
                qp[j] = (qp[j] + diff * q[j, t]) / (1 + diff)
                p[j] /= (1 + diff)
    return p


def binary_svc_predict_proba(k_vec: np.ndarray, est: dict) -> np.ndarray:
    """Match sklearn SVC(probability=True) for a binary precomputed kernel."""
    support = np.asarray(est["support"], dtype=np.int64)
    dual = np.asarray(est["dual_coef"], dtype=np.float64)
    dec_sk = float(np.dot(dual, k_vec[support]) + est["intercept"])
    dec_libsvm = -dec_sk
    s = min(max(_sigmoid_predict(dec_libsvm, est["probA"], est["probB"]), 1e-7), 1.0 - 1e-7)
    return _multiclass_probability([[0.0, s], [1.0 - s, 0.0]])


def ovr_predict_proba(k_vec: np.ndarray, estimators: list[dict]) -> np.ndarray:
    pos = np.array([binary_svc_predict_proba(k_vec, est)[1] for est in estimators], dtype=np.float64)
    pos = np.clip(pos, 1e-15, 1.0)
    return pos / pos.sum()


clahe_processor = CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8))

infer_transform = transforms.Compose([
    clahe_processor,
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class KneeOAPipeline:
    def __init__(self) -> None:
        self.model: HQNN_FeatureLearner | None = None
        self.qsvm = None
        self.support_states: np.ndarray | None = None
        self.class_names = list(CLASS_NAMES)
        self.device = torch.device("cpu")
        self.qsvm_estimators: list[dict] | None = None

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.qsvm is not None

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = HQNN_FeatureLearner().to(self.device)
        model.load_state_dict(checkpoint["hqnn_state_dict"])
        model.eval()
        self.model = model
        self.qsvm = checkpoint["qsvm_classifier"]
        self.support_states = get_quantum_states(checkpoint["support_vectors_quantum"])
        self.class_names = list(checkpoint.get("class_names", CLASS_NAMES))
        self.qsvm_estimators = []
        for est in self.qsvm.estimators_:
            self.qsvm_estimators.append({
                "support": est.support_.astype(int).tolist(),
                "dual_coef": est.dual_coef_.ravel().astype(float).tolist(),
                "intercept": float(est.intercept_.ravel()[0]),
                "probA": float(np.asarray(est.probA_).ravel()[0]),
                "probB": float(np.asarray(est.probB_).ravel()[0]),
            })
        return True

    def predict_pil(self, raw_img: Image.Image) -> dict:
        if not self.loaded:
            raise RuntimeError("x-ray model is not loaded")
        raw_img = raw_img.convert("RGB")
        tensor_img = infer_transform(raw_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vec = self.model.forward_quantum_features(tensor_img).cpu().numpy()
        test_state = get_quantum_states(q_vec)
        k_vec = np.square(np.abs(np.dot(test_state, self.support_states.T)))[0]
        pred_idx = int(self.qsvm.predict(k_vec.reshape(1, -1))[0])
        probs = np.asarray(self.qsvm.predict_proba(k_vec.reshape(1, -1))[0], dtype=np.float64)
        oa_probability = float(probs[2] + probs[3] + probs[4])
        return {
            "probability": oa_probability,
            "kl_grade": pred_idx,
            "confidence": float(probs[pred_idx]),
            "grade_label": self.class_names[pred_idx],
            "interpretation": CLINICAL_DESCRIPTIONS[pred_idx],
            "class_probabilities": {
                f"KL-{i}": float(probs[i]) for i in range(len(probs))
            },
        }

    def predict_bytes(self, raw: bytes) -> dict:
        image = Image.open(io.BytesIO(raw))
        return self.predict_pil(image)
