# pdc-a2-fa23-bcs-077 — Food-101 multi-GPU training, Docker serving, Jenkins retraining

CSC334 Parallel and Distributed Computing, Assignment 2 (FA23-BCS-077).

| Item | Value |
|---|---|
| Split | `python split.py config/FA23-BCS-077.json <food-101 dir> .` → `train=70700 test=20200` |
| Training | Kaggle notebook `kaggle/train.py` (GPU T4 x2, PyTorch DDP) |
| Image | Docker Hub `sirajkazim/fa23-bcs-077-food101` (`latest`, `build-N`) |
| Pipeline | Jenkins Freestyle job, triggered by GitHub webhook on push of `data/batch_*.csv` |

## Layout
- `config/FA23-BCS-077.json` — per-student split config
- `split.py` — split script (Appendix A, unchanged)
- `train.txt`, `test.txt` — my split (image IDs only; images stay on Kaggle)
- `data/` — new data batches (`image_id,label`)
- `kaggle/` — `train.py` and `kernel-metadata.json`
- `app/` — FastAPI service (`GET /accuracy`, `POST /predict`)
- `Dockerfile`
- `jenkins/` — the Jenkins build script
