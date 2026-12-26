"""HTTP service for the from-scratch emotion classifier.

    uvicorn serve.app:app --port 8000

Endpoints
  GET  /health            liveness
  GET  /ready             model loaded, with model metadata
  POST /v1/predict        {"text": "..."}               -> label, probabilities
  POST /v1/predict/batch  {"texts": ["...", ...]}       -> one result per text (max 256)
  GET  /v1/monitor        drift monitor state (PSI, confidence, OOV rate, alert)
  POST /v1/feedback       {"user_id": "...", "correct": true}  outcome for the A/B experiment
  GET  /v1/experiment     A/B state: traffic split check, rates, z-test, sequential test
  GET  /metrics           Prometheus metrics

A/B testing (serve/ab.py) is on when AB_EXPERIMENT names an experiment. A
request that carries a user_id is then assigned to A (most likely label) or B
(neutral only when the model is at least AB_NEUTRAL_THRESHOLD sure), always the
same variant for the same user, and the response says which one it got.

The model is the ONNX export of the TextCNN (serve/export.py). Inference runs
in onnxruntime, so the image needs neither PyTorch nor a GPU. No text is
stored: the monitor keeps only predicted labels, confidences and OOV shares.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .ab import Experiment, decide
from .monitor import DriftMonitor
from .textproc import Encoder

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
MAX_BATCH = 256

meta = json.loads((MODEL_DIR / "meta.json").read_text())
LABELS: list[str] = meta["labels"]
encoder = Encoder(json.loads((MODEL_DIR / "vocab.json").read_text()), meta["max_len"])
opts = ort.SessionOptions()
opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
session = ort.InferenceSession(str(MODEL_DIR / "emotion_textcnn.onnx"), opts,
                               providers=["CPUExecutionProvider"])
monitor = DriftMonitor(meta["reference"]["label_distribution"], meta["reference"]["mean_confidence"],
                       len(LABELS), window=int(os.environ.get("MONITOR_WINDOW", "250")),
                       ref_oov=meta["reference"].get("oov_rate", 0.0))

AB_NAME = os.environ.get("AB_EXPERIMENT")
experiment = (Experiment(AB_NAME, split=float(os.environ.get("AB_SPLIT", "0.5")),
                         neutral_threshold=float(os.environ.get("AB_NEUTRAL_THRESHOLD", "0.6")))
              if AB_NAME else None)

REQS = Counter("emotion_requests_total", "Prediction requests", ["endpoint"])
PREDS = Counter("emotion_predictions_total", "Predicted labels", ["label"])
LAT = Histogram("emotion_inference_seconds", "Model inference time per request", ["endpoint"],
                buckets=(.0005, .001, .002, .005, .01, .02, .05, .1, .25, .5, 1))
CONF = Histogram("emotion_confidence", "Top-class probability", buckets=[i / 10 for i in range(1, 11)])
PSI = Gauge("emotion_drift_psi", "PSI of predicted labels in the monitor window vs reference")
MCONF = Gauge("emotion_window_mean_confidence", "Mean confidence in the monitor window")
ALERT = Gauge("emotion_drift_alert", "1 while the drift monitor raises an alert")
VARIANT = Counter("emotion_ab_requests_total", "Requests per A/B variant", ["variant"])

app = FastAPI(title="Emotion in dialogue", version=meta.get("onnx_sha256", "dev"))


class One(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    user_id: str | None = Field(None, max_length=200)


class Many(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    user_id: str | None = Field(None, max_length=200)


class Feedback(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=200)
    correct: bool


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def infer(texts: list[str], endpoint: str, user_id: str | None = None) -> list[dict]:
    REQS.labels(endpoint).inc()
    ids, oov = encoder.batch(texts)
    t0 = time.perf_counter()
    p = softmax(session.run(None, {"token_ids": ids})[0])
    LAT.labels(endpoint).observe(time.perf_counter() - t0)
    variant = experiment.variant(user_id) if experiment and user_id else None
    labels = decide(p, variant or "A", experiment.neutral_threshold if experiment else 1.0)
    if variant:
        VARIANT.labels(variant).inc(len(texts))
    out = []
    for row, o, k in zip(p, oov, labels):
        k = int(k)
        PREDS.labels(LABELS[k]).inc()
        CONF.observe(float(row[k]))
        monitor.update(k, float(row[k]), o)
        out.append({"label": LABELS[k], "confidence": round(float(row[k]), 4),
                    "probabilities": {lab: round(float(v), 4) for lab, v in zip(LABELS, row)}})
        if variant:
            out[-1]["variant"] = variant
    st = monitor.state()
    if st["psi"] is not None:
        PSI.set(st["psi"])
        MCONF.set(st["mean_confidence"])
    ALERT.set(1 if st["alert"] else 0)
    return out


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {"status": "ready", "model": meta["model"], "trained_on": meta["train"],
            "test_dailydialog": meta["test_dailydialog"], "onnx_sha256": meta["onnx_sha256"]}


@app.post("/v1/predict")
def predict(req: One):
    return infer([req.text], "single", req.user_id)[0]


@app.post("/v1/predict/batch")
def predict_batch(req: Many):
    return {"results": infer(req.texts, "batch", req.user_id)}


@app.get("/v1/monitor")
def monitor_state():
    return {"window": monitor.window, "reference": meta["reference"], **monitor.state()}


@app.post("/v1/feedback")
def feedback(req: Feedback):
    if experiment is None:
        raise HTTPException(404, "no A/B experiment is running")
    experiment.feedback(req.user_id, req.correct)
    return {"status": "recorded"}


@app.get("/v1/experiment")
def experiment_state():
    if experiment is None:
        raise HTTPException(404, "no A/B experiment is running")
    return experiment.decision()


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
