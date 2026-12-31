"""Export HQNN bottleneck ONNX + QSVM JSON for in-browser inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pipeline import HQNNAngles, HQNN_FeatureLearner, get_quantum_states, quantum_features  # noqa: E402

CKPT = ROOT / "calibrated_multiclass_hqnn_qsvm_system.pth"
WEB_MODELS = ROOT.parents[1] / "apps" / "web" / "models"
ONNX_PATH = WEB_MODELS / "xray_hqnn_features.onnx"
JSON_PATH = WEB_MODELS / "xray_qsvm.json"


def main() -> None:
    WEB_MODELS.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = HQNN_FeatureLearner()
    model.load_state_dict(ck["hqnn_state_dict"])
    model.eval()

    try:
        import pennylane as qml

        n_qubits, q_layers = 4, 2
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def qnode_circuit(inputs, weights):
            for i in range(n_qubits):
                qml.RY(inputs[:, i], wires=i)
            for layer in range(q_layers):
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
                for i in range(n_qubits):
                    qml.RY(weights[layer, i], wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        angles = torch.tensor([[0.2, -0.4, 0.7, -1.1]], dtype=torch.float32)
        w = model.q_weights.detach()
        with torch.no_grad():
            pl = torch.stack(qnode_circuit(angles, w), dim=1).cpu().numpy()
        ours = quantum_features(angles.numpy(), w.cpu().numpy())
        err = float(np.max(np.abs(pl - ours)))
        print(f"quantum sim vs pennylane max abs err: {err:.6e}")
        if err > 1e-5:
            raise SystemExit("quantum simulator does not match PennyLane; aborting export")
    except ImportError:
        print("pennylane not installed; skipping circuit check")

    dummy = torch.randn(1, 3, 224, 224)
    exporter = HQNNAngles(model).eval()
    torch.onnx.export(
        exporter,
        dummy,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["angles"],
        opset_version=18,
        dynamo=False,
    )
    print("wrote", ONNX_PATH, "bytes", ONNX_PATH.stat().st_size)

    estimators = []
    rng = np.random.default_rng(0)
    k_test = rng.random((1, 800))
    for i, est in enumerate(ck["qsvm_classifier"].estimators_):
        rec = {
            "support": est.support_.astype(int).tolist(),
            "dual_coef": est.dual_coef_.ravel().astype(float).tolist(),
            "intercept": float(est.intercept_.ravel()[0]),
            "probA": float(np.asarray(est.probA_).ravel()[0]),
            "probB": float(np.asarray(est.probB_).ravel()[0]),
        }
        support = np.asarray(rec["support"])
        dual = np.asarray(rec["dual_coef"])
        dec = float(np.dot(dual, k_test[0, support]) + rec["intercept"])
        sk_dec = float(est.decision_function(k_test)[0])
        p0 = 1.0 / (1.0 + np.exp(dec * rec["probA"] + rec["probB"]))
        p1 = 1.0 - p0
        sk_proba = est.predict_proba(k_test)[0]
        print(
            f"est {i} dec err {abs(dec-sk_dec):.3e} "
            f"p1={p1:.6f} sklearn={sk_proba[1]:.6f} p0match={abs(p0-sk_proba[0]):.3e}"
        )
        estimators.append(rec)

    payload = {
        "q_weights": model.q_weights.detach().cpu().numpy().astype(float).tolist(),
        "support_vectors_quantum": np.asarray(ck["support_vectors_quantum"]).astype(float).tolist(),
        "class_names": list(ck.get("class_names", [])),
        "estimators": estimators,
        "input_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "clahe": {"clipLimit": 2.0, "tilesX": 8, "tilesY": 8},
    }
    JSON_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print("wrote", JSON_PATH, "bytes", JSON_PATH.stat().st_size)

    with torch.no_grad():
        angles = exporter(dummy).numpy()
    q_vec = quantum_features(angles * (np.pi / 2.0), model.q_weights.detach().cpu().numpy())
    states = get_quantum_states(q_vec)
    support_states = get_quantum_states(np.asarray(ck["support_vectors_quantum"]))
    k_vec = np.square(np.abs(np.dot(states, support_states.T)))
    pred = int(ck["qsvm_classifier"].predict(k_vec)[0])
    print("sanity random-image KL grade", pred, "k_vec shape", k_vec.shape)


if __name__ == "__main__":
    main()
