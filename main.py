
import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from typing import List, Optional
import time

from predictor import predict, predict_batch


app = FastAPI(
    title       = "URL Threat Detection API",
    description = (
        "Detects malicious URLs using a stacking ensemble of "
        "LightGBM + Character-CNN models. "
        "Classifies URLs as: benign, phishing, malware, or defacement."
    ),
    version     = "2.1.0",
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


class EvaluationItem(BaseModel):
    url:        str
    true_label: str

    @field_validator('true_label')
    @classmethod
    def validate_label(cls, v):
        valid = {'benign', 'phishing', 'malware', 'defacement'}
        if v.lower().strip() not in valid:
            raise ValueError(f'true_label must be one of: {valid}')
        return v.lower().strip()


class EvaluationRequest(BaseModel):
    items: List[EvaluationItem]

    @field_validator('items')
    @classmethod
    def items_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('items list must not be empty')
        if len(v) > 500:
            raise ValueError('Maximum 500 items per evaluation request')
        return v



@app.get("/", tags=["Health"])
def root():
    """API status and information"""
    return {
        "name":        "URL Threat Detection API",
        "version":     "2.1.0",
        "status":      "running",
        "description": "Classifies URLs as benign, phishing, malware, or defacement",
        "endpoints": {
            "single":   "POST /predict",
            "batch":    "POST /predict/batch",
            "evaluate": "POST /evaluate",
            "health":   "GET  /health",
            "docs":     "GET  /docs",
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
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/predict", tags=["Prediction"])
def predict_single(request: URLRequest):
    """
    Predict the threat class of a single URL.

    - **url**: The URL to analyze

    Returns label, confidence, per-class probabilities, and whether the URL is malicious.
    """
    start  = time.time()
    result = predict(request.url)

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    result["response_time_ms"] = round((time.time() - start) * 1000, 2)
    return result


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch_endpoint(request: BatchURLRequest):
    """
    Predict threat class for a batch of URLs (max 100 per request).

    - **urls**: List of URLs to analyze

    Returns predictions for all URLs plus summary statistics.
    """
    start   = time.time()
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


@app.post("/evaluate", tags=["Evaluation"])
def evaluate(request: EvaluationRequest):
    start      = time.time()
    CLASSES    = ["benign", "defacement", "malware", "phishing"]

    urls        = [item.url        for item in request.items]
    true_labels = [item.true_label for item in request.items]
    predictions = predict_batch(urls)

    # ── PER-URL RESULTS ──────────────────────────────────────
    per_url_results = []
    correct         = 0

    for item, pred, true_label in zip(request.items, predictions, true_labels):
        predicted_label = pred.get("label", "error")
        is_correct      = predicted_label == true_label
        if is_correct:
            correct += 1

        per_url_results.append({
            "url":             item.url,
            "true_label":      true_label,
            "predicted_label": predicted_label,
            "correct":         is_correct,
            "confidence":      pred.get("confidence", 0),
            "is_malicious":    pred.get("is_malicious", False),
            "source":          pred.get("source", "model"),
            "probabilities":   pred.get("probabilities", {}),
        })

    total = len(request.items)

    confusion = {
        true_cls: {pred_cls: 0 for pred_cls in CLASSES}
        for true_cls in CLASSES
    }
    for r in per_url_results:
        t = r["true_label"]
        p = r["predicted_label"]
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1

    class_metrics = {}
    for cls in CLASSES:
        tp = confusion[cls][cls]
        fp = sum(confusion[other][cls] for other in CLASSES if other != cls)
        fn = sum(confusion[cls][other] for other in CLASSES if other != cls)
        tn = total - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        support   = sum(confusion[cls].values())
        fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr       = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        class_metrics[cls] = {
            "precision":           round(precision, 4),
            "recall":              round(recall, 4),
            "f1_score":            round(f1, 4),
            "support":             support,
            "true_positives":      tp,
            "false_positives":     fp,
            "false_negatives":     fn,
            "true_negatives":      tn,
            "false_positive_rate": round(fpr, 4),
            "miss_rate":           round(fnr, 4),
        }

    overall_accuracy   = correct / total if total > 0 else 0.0
    macro_precision    = sum(m["precision"] for m in class_metrics.values()) / len(CLASSES)
    macro_recall       = sum(m["recall"]    for m in class_metrics.values()) / len(CLASSES)
    macro_f1           = sum(m["f1_score"]  for m in class_metrics.values()) / len(CLASSES)
    total_support      = sum(m["support"]   for m in class_metrics.values())
    weighted_precision = sum(m["precision"] * m["support"] for m in class_metrics.values()) / total_support if total_support > 0 else 0.0
    weighted_recall    = sum(m["recall"]    * m["support"] for m in class_metrics.values()) / total_support if total_support > 0 else 0.0
    weighted_f1        = sum(m["f1_score"]  * m["support"] for m in class_metrics.values()) / total_support if total_support > 0 else 0.0

    wrong_predictions = [r for r in per_url_results if not r["correct"]]

    correct_confs    = [r["confidence"] for r in per_url_results if r["correct"]     and r["source"] == "model"]
    wrong_confs      = [r["confidence"] for r in per_url_results if not r["correct"] and r["source"] == "model"]
    avg_conf_correct = sum(correct_confs) / len(correct_confs) if correct_confs else 0.0
    avg_conf_wrong   = sum(wrong_confs)   / len(wrong_confs)   if wrong_confs   else 0.0

    conf_buckets = {"0-60%": 0, "60-80%": 0, "80-95%": 0, "95-100%": 0}
    for r in per_url_results:
        if not r["correct"] and r["source"] == "model":
            c = r["confidence"] * 100
            if   c < 60:  conf_buckets["0-60%"]    += 1
            elif c < 80:  conf_buckets["60-80%"]   += 1
            elif c < 95:  conf_buckets["80-95%"]   += 1
            else:         conf_buckets["95-100%"]  += 1

    true_dist = {cls: 0 for cls in CLASSES}
    pred_dist = {cls: 0 for cls in CLASSES}
    for r in per_url_results:
        if r["true_label"]      in true_dist: true_dist[r["true_label"]]      += 1
        if r["predicted_label"] in pred_dist: pred_dist[r["predicted_label"]] += 1

    return {

        "summary": {
            "total_urls":       total,
            "correct":          correct,
            "wrong":            total - correct,
            "overall_accuracy": round(overall_accuracy * 100, 2),
            "response_time_ms": round((time.time() - start) * 1000, 2),
        },

        "overall_metrics": {
            "accuracy":           round(overall_accuracy, 4),
            "macro_precision":    round(macro_precision, 4),
            "macro_recall":       round(macro_recall, 4),
            "macro_f1":           round(macro_f1, 4),
            "weighted_precision": round(weighted_precision, 4),
            "weighted_recall":    round(weighted_recall, 4),
            "weighted_f1":        round(weighted_f1, 4),
        },

        "per_class_metrics": class_metrics,

        "confusion_matrix": {
            "labels":      CLASSES,
            "matrix":      [[confusion[t][p] for p in CLASSES] for t in CLASSES],
            "explanation": "rows=true_label, columns=predicted_label"
        },

        "confidence_analysis": {
            "avg_confidence_when_correct":              round(avg_conf_correct * 100, 2),
            "avg_confidence_when_wrong":                round(avg_conf_wrong   * 100, 2),
            "wrong_predictions_by_confidence_bucket":   conf_buckets,
            "note": "High confidence on wrong predictions means model is confidently wrong — dangerous in production"
        },

        "label_distribution": {
            "true_labels":      true_dist,
            "predicted_labels": pred_dist,
        },

        "wrong_predictions": wrong_predictions,

        "per_url_results": per_url_results,
    }