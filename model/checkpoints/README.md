# Checkpoints

| File | Description |
|------|-------------|
| `gait_oa_classifier.pt` | Trained bidirectional GRU classifier for OA risk from gait pose sequences |

Created by:

```bash
venv\Scripts\python train.py
```

Used by:

```bash
venv\Scripts\python predict.py --video samples\016_NM_02.MOV
venv\Scripts\python live_predict.py
```
