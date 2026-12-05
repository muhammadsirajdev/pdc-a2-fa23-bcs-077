"""Food-101 classifier service (FA23-BCS-077).

GET  /accuracy -> metrics of the model that is being served (read from metrics.json)
POST /predict  -> multipart field "image" -> {"label": <class>, "confidence": <0..1>}
GET  /health   -> liveness check used by Docker and Jenkins
"""
import io
import json
import os
from pathlib import Path

import torch
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
METRIC_KEYS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))

with open(MODEL_DIR / "metrics.json") as f:
    METRICS = json.load(f)

ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=False)
CLASSES = ckpt["classes"]
model = getattr(torchvision.models, ckpt.get("arch", "resnet50"))(weights=None, num_classes=len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

# Must be identical to the evaluation transform in kaggle/train.py
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier (FA23-BCS-077)")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    out = {k: METRICS[k] for k in METRIC_KEYS}
    out["accuracy"] = float(out["accuracy"])
    out["gpus"] = int(out["gpus"])
    out["train_minutes"] = float(out["train_minutes"])
    return out


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    x = EVAL_TF(img).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(dim=0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
