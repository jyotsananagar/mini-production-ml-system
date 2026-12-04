"""
FastAPI online scoring service for card-transaction fraud.

Endpoints
  GET  /health          liveness + readiness (which models are loaded)
  POST /predict         score one transaction
  POST /predict/batch   score up to 1,000 transactions in one vectorised call
  GET  /metrics         in-process operational counters (requests, errors,
                        fallbacks, latency percentiles) for the monitoring stack

Run:  uvicorn serving.app:app --host 0.0.0.0 --port 8000
"""
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.model_service import ModelService, ScoringError
from serving.schemas import BatchRequest, BatchResponse, Health, Prediction, Transaction

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fraud_api")

STATE = {"svc": None}
COUNTERS = {"requests": 0, "transactions_scored": 0, "validation_errors": 0,
            "scoring_errors": 0, "fallback_responses": 0, "flagged": 0}
LATENCIES_MS = deque(maxlen=10_000)          # rolling window for /metrics
MAX_MISSING_FOR_AUTO_DECISION = 15           # more than half of the 30 inputs


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["svc"] = ModelService()             # load artifacts once at start-up
    log.info(json.dumps({"event": "startup", "status": STATE["svc"].status,
                         "model_version": STATE["svc"].version}))
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Malformed payloads get a clean 422 listing every problem field."""
    COUNTERS["validation_errors"] += 1
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "problem": e["msg"]} for e in exc.errors()]
    log.info(json.dumps({"event": "rejected", "path": request.url.path, "errors": errors[:5]}))
    return JSONResponse(status_code=422, content={"error": "invalid_payload", "details": errors})


def _score(transactions):
    svc: ModelService = STATE["svc"]
    df = pd.DataFrame([t.model_dump() for t in transactions])
    try:
        proba, thr, used = svc.score(df)
    except ScoringError as e:
        COUNTERS["scoring_errors"] += 1
        log.error(json.dumps({"event": "scoring_failed", "error": str(e)}))
        # last line of defence: explicit error, the payment system applies its own default
        raise HTTPException(status_code=503, detail="Scoring unavailable - apply default policy (manual review)")
    warn = svc.input_warnings(df)
    if used != "primary_lightgbm":
        COUNTERS["fallback_responses"] += len(df)
    # too little information to trust any model -> send to a human
    n_missing = df.reindex(columns=svc.features).isna().sum(axis=1).to_numpy()
    preds = []
    for i, t in enumerate(transactions):
        flag = bool(proba[i] >= thr)
        if n_missing[i] > MAX_MISSING_FOR_AUTO_DECISION and not flag:
            flag = True
            warn[i].append(f"{n_missing[i]} of {len(svc.features)} features missing - routed to manual review")
        preds.append(Prediction(transaction_id=t.transaction_id, fraud_probability=round(float(proba[i]), 6),
                                is_fraud=flag, decision="REVIEW" if flag else "APPROVE", threshold=thr,
                                model_used=used, model_version=svc.version, warnings=warn[i]))
    COUNTERS["transactions_scored"] += len(preds)
    COUNTERS["flagged"] += sum(p.is_fraud for p in preds)
    return preds


@app.get("/health", response_model=Health)
def health():
    svc: ModelService = STATE["svc"]
    return Health(status=svc.status, model_version=svc.version, primary_loaded=svc.primary is not None,
                  fallback_loaded=svc.fallback is not None, uptime_seconds=round(time.time() - svc.started, 1))


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction):
    t0 = time.perf_counter()
    COUNTERS["requests"] += 1
    pred = _score([txn])[0]
    ms = (time.perf_counter() - t0) * 1000
    LATENCIES_MS.append(ms)
    log.info(json.dumps({"event": "predict", "id": pred.transaction_id, "p": pred.fraud_probability,
                         "decision": pred.decision, "model": pred.model_used, "ms": round(ms, 2)}))
    return pred


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    COUNTERS["requests"] += 1
    preds = _score(req.transactions)
    ms = (time.perf_counter() - t0) * 1000
    LATENCIES_MS.append(ms)
    log.info(json.dumps({"event": "predict_batch", "n": len(preds), "ms": round(ms, 2)}))
    return BatchResponse(predictions=preds, count=len(preds), latency_ms=round(ms, 2))


@app.get("/metrics")
def metrics():
    lat = np.array(LATENCIES_MS) if LATENCIES_MS else np.array([0.0])
    scored = max(COUNTERS["transactions_scored"], 1)
    return {**COUNTERS,
            "flag_rate": round(COUNTERS["flagged"] / scored, 5),
            "fallback_rate": round(COUNTERS["fallback_responses"] / scored, 5),
            "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 3),
                           "p95": round(float(np.percentile(lat, 95)), 3),
                           "p99": round(float(np.percentile(lat, 99)), 3)},
            "status": STATE["svc"].status}
