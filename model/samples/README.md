# Sample Videos

Short example gait clips for testing inference (side view, full body).

| File | Expected class | Notes |
|------|----------------|-------|
| `016_NM_02.MOV` | Normal (`NL`) | Healthy gait |
| `011_KOA_02_SV.MOV` | Severe (`SV`) | Knee OA gait |

Run:

```bash
venv\Scripts\python predict.py --video samples\016_NM_02.MOV
```
