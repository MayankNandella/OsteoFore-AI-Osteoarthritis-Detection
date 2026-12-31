# Knee X-ray OA model (HQNN + QSVM)

Same architecture as `xray/knee-oa-portal`:

1. CLAHE contrast enhancement  
2. ResNet-18 bottleneck → 4 quantum angles  
3. 4-qubit VQC (PennyLane-equivalent statevector)  
4. Quantum kernel + One-vs-Rest SVM (5 KL grades)

Weights: `calibrated_multiclass_hqnn_qsvm_system.pth`

Browser copies (used on Vercel):

- `Website/apps/web/models/xray_hqnn_features.onnx`
- `Website/apps/web/models/xray_qsvm.json`

Regenerate them after changing the checkpoint:

```bash
python export_browser.py
```
