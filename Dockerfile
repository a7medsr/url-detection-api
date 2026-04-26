
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY predictor.py .
COPY main.py .

COPY Models/model_lgbm_v2.pkl         ./Models/model_lgbm_v2.pkl
COPY Models/model_cnn.keras           ./Models/model_cnn.keras
COPY Models/model_meta_learner_v2.pkl ./Models/model_meta_learner_v2.pkl
COPY Models/label_encoder_v2.pkl      ./Models/label_encoder_v2.pkl
COPY Models/cnn_vocab.json            ./Models/cnn_vocab.json
COPY Models/cnn_config.json           ./Models/cnn_config.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start the API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
