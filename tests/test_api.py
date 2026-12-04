"""Schema validation, inference integrity, robustness and fallback tests.

Run:  pytest -q
"""
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import serving.app as api
from serving.model_service import ModelService


def txn(**over):
    base = {"transaction_id": "t1", "Time": 150000.0, "Amount": 42.5, **{f"V{i}": 0.1 for i in range(1, 29)}}
    base.update(over)
    return base


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


# ---------------------------------------------------------------- happy path
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["primary_loaded"]


def test_predict_valid(client):
    r = client.post("/predict", json=txn())
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in ("APPROVE", "REVIEW")
    assert body["model_used"] == "primary_lightgbm"
    assert body["transaction_id"] == "t1"


def test_batch_keeps_ids_and_order(client):
    items = [txn(transaction_id=f"id{i}", Amount=float(i)) for i in range(25)]
    r = client.post("/predict/batch", json={"transactions": items})
    assert r.status_code == 200
    assert [p["transaction_id"] for p in r.json()["predictions"]] == [f"id{i}" for i in range(25)]


# ---------------------------------------------------------------- malformed payloads -> 422
@pytest.mark.parametrize("payload", [
    txn(Amount="abc"),                               # wrong type
    txn(Amount=-5),                                  # negative amount
    txn(Time=-1),                                    # negative time
    {k: v for k, v in txn().items() if k != "Amount"},  # required field missing
    txn(amout=3),                                    # unknown / misspelled field
    txn(transaction_id=""),                          # empty id
    txn(V3="1e999"),                                 # infinity as string
])
def test_malformed_rejected(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_payload"


def test_non_json_body_rejected(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


# ---------------------------------------------------------------- robustness
def test_missing_pca_features_are_imputed(client):
    p = txn(); p.pop("V4"); p["V7"] = None
    r = client.post("/predict", json=p)
    assert r.status_code == 200
    assert any("imputed" in w for w in r.json()["warnings"])


def test_extreme_outlier_is_clipped_not_crashing(client):
    r = client.post("/predict", json=txn(V14=-1e9, Amount=999_999))
    assert r.status_code == 200
    body = r.json()
    assert math.isfinite(body["fraud_probability"])
    assert any("outside training range" in w for w in body["warnings"])


def test_deterministic():
    svc = ModelService()
    df = pd.DataFrame([txn()])
    p1, _, _ = svc.score(df)
    p2, _, _ = svc.score(df)
    assert np.array_equal(p1, p2)


def test_serialized_model_matches_metadata():
    svc = ModelService()
    assert svc.primary is not None and svc.fallback is not None
    assert 0 < svc.meta["primary"]["threshold"] < 1
    assert svc.features[0] == "Time" and svc.features[-1] == "Amount"


# ---------------------------------------------------------------- fallback chain
def test_fallback_to_logreg_when_primary_fails(client):
    svc = api.STATE["svc"]
    svc.force_primary_failure = True
    try:
        r = client.post("/predict", json=txn())
        assert r.status_code == 200 and r.json()["model_used"] == "fallback_logreg"
        assert client.get("/health").json()["status"] == "degraded"
    finally:
        svc.force_primary_failure = False


def test_fallback_to_rule_when_both_models_fail(client):
    svc = api.STATE["svc"]
    saved = svc.primary, svc.fallback
    svc.primary = svc.fallback = None
    try:
        r = client.post("/predict", json=txn())
        assert r.status_code == 200 and r.json()["model_used"] == "fallback_rule"
    finally:
        svc.primary, svc.fallback = saved


def test_503_when_everything_fails(client):
    svc = api.STATE["svc"]
    saved = svc.primary, svc.fallback, svc.rule
    svc.primary = svc.fallback = None
    svc.rule = {"feature": "does_not_exist", "threshold": 0}
    try:
        assert client.post("/predict", json=txn()).status_code == 503
    finally:
        svc.primary, svc.fallback, svc.rule = saved


def test_metrics_endpoint(client):
    m = client.get("/metrics").json()
    assert m["requests"] > 0 and "p95" in m["latency_ms"]


def test_mostly_missing_routed_to_review(client):
    p = {"transaction_id": "m", "Time": 100.0, "Amount": 10.0}
    r = client.post("/predict", json=p)
    assert r.status_code == 200 and r.json()["decision"] == "REVIEW"
