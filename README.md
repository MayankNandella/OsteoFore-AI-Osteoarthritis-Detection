# Osteofore (oa-sathi)

Master folder for the **website**, the **gait OA model**, and the **knee X-ray model**.  
Live site: [https://oa-sathi.vercel.app/](https://oa-sathi.vercel.app/)

```
Website/                          ← you are here (master)
├── apps/
│   ├── web/                     # Production website (Vercel)
│   │   ├── index.html
│   │   ├── partials/steps/gait.html
│   │   ├── js/                  # gait.js, gait-local.js, xray-local.js, …
│   │   └── models/              # Browser copies (ONNX + MediaPipe + X-ray)
│   │       ├── gait_oa_classifier.onnx
│   │       ├── pose_landmarker_lite.task
│   │       ├── xray_hqnn_features.onnx
│   │       └── xray_qsvm.json
│   ├── api/                     # Optional FastAPI (local GPU/CPU inference)
│   └── web-react/               # React rewrite (WIP)
│
├── model/                       # Gait OA PyTorch project + X-ray pipeline
│   ├── checkpoints/
│   │   └── gait_oa_classifier.pt
│   └── xray/
│       └── calibrated_multiclass_hqnn_qsvm_system.pth
│
├── vercel.json
└── package.json
```

| Part | Role |
|------|------|
| `apps/web` | Patient UI: upload walk / live camera, EL MD SV NL, then X-ray, score |
| `apps/web/models` | Weights the **browser** loads on any device |
| `model` | Gait training + original PyTorch checkpoint |
| `model/xray` | Knee X-ray HQNN + QSVM pipeline (from `xray/knee-oa-portal`) |
| `apps/api` | Optional server that calls `model/` |

The gait ONNX file in `apps/web/models` is exported from `model/checkpoints/gait_oa_classifier.pt`.  
The X-ray ONNX + QSVM JSON are exported from `model/xray/calibrated_multiclass_hqnn_qsvm_system.pth`.

## Run the website

```bash
npm run dev:web
```

Open [http://localhost:3000](http://localhost:3000).

## Run the PyTorch model (optional)

```bash
cd model
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python predict.py --video samples\016_NM_02.MOV
python live_predict.py
```

## Deploy

```bash
npx vercel --prod
```

Only `apps/web` is uploaded (HTML/JS + browser model files).
