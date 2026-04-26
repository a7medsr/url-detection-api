
import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from typing import List
import time

from predictor import predict, predict_batch


app = FastAPI(
    title       = "URL Threat Detection API",
    description = (
        "Detects malicious URLs using a stacking ensemble of "
        "LightGBM + Character-CNN models. "
        "Classifies URLs as: benign, phishing, malware, or defacement."
    ),
    version     = "2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)



class URLRequest(BaseModel):
    url: str

    @field_validator('url')
    @classmethod
    def url_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('URL must not be empty')
        return v.strip()


class BatchURLRequest(BaseModel):
    urls: List[str]

    @field_validator('urls')
    @classmethod
    def urls_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('URLs list must not be empty')
        if len(v) > 100:
            raise ValueError('Maximum 100 URLs per batch request')
        return v


class PredictionResponse(BaseModel):
    url:           str
    label:         str
    confidence:    float
    probabilities: dict
    is_malicious:  bool
    source:        str
    response_time_ms: float


class BatchPredictionResponse(BaseModel):
    results:       List[dict]
    total:         int
    malicious:     int
    benign:        int
    response_time_ms: float



@app.get("/", tags=["Health"])
def root():
    """API status and information"""
    return {
        "name":        "URL Threat Detection API",
        "version":     "2.0.0",
        "status":      "running",
        "description": "Classifies URLs as benign, phishing, malware, or defacement",
        "endpoints": {
            "single":  "POST /predict",
            "batch":   "POST /predict/batch",
            "health":  "GET /health",
            "docs":    "GET /docs",
        },
        "model": {
            "architecture": "Stacking Ensemble (LightGBM + Character-CNN)",
            "features":     31,
            "classes":      ["benign", "defacement", "malware", "phishing"],
            "accuracy":     "97.10%",
            "macro_f1":     "97.56%",
            "roc_auc":      "99.73%",
        }
    }


@app.get("/health", tags=["Health"])
def health():
    """Health check endpoint — use this for Docker health checks"""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(request: URLRequest):
    """
    Predict the threat class of a single URL.

    - **url**: The URL to analyze (http/https — added automatically if missing)

    Returns label, confidence, per-class probabilities, and whether the URL is malicious.
    """
    start = time.time()

    result = predict(request.url)

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    result["response_time_ms"] = round((time.time() - start) * 1000, 2)
    return result


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch_endpoint(request: BatchURLRequest):
    """
    Predict threat class for a batch of URLs (max 100 per request).

    - **urls**: List of URLs to analyze

    Returns predictions for all URLs plus summary statistics.
    """
    start = time.time()

    results = predict_batch(request.urls)

    malicious_count = sum(1 for r in results if r.get("is_malicious", False))
    benign_count    = sum(1 for r in results if not r.get("is_malicious", True))

    return {
        "results":          results,
        "total":            len(results),
        "malicious":        malicious_count,
        "benign":           benign_count,
        "response_time_ms": round((time.time() - start) * 1000, 2),
    }
