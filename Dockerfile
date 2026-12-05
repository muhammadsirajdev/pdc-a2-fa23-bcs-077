# Food-101 classifier service (FA23-BCS-077), CPU inference
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# 1) CPU-only PyTorch (small image, < 2 GB RAM at runtime); cached layer
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1

# 2) web stack; cached layer
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# 3) application code
COPY app/main.py app/main.py

# 4) model + metrics written by the Kaggle training run (changes on every deploy, so it is the last layer)
COPY app/model/model.pt app/model/metrics.json app/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
