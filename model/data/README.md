# Data

| Path | Description |
|------|-------------|
| `manifest.csv` | Index of extracted pose files (label, subject, fps, frames) |
| `poses/*.npz` | Per-video MediaPipe landmarks `(T, 33, 4)` |

Labels:

- `EL` — Early Risk
- `MD` — Moderate Risk
- `SV` — Severe
- `NL` — Normal

Regenerate poses from the raw KOA video dataset (place videos under `../KOA-NM` or pass `--video-dir`):

```bash
venv\Scripts\python extract_poses.py
```
