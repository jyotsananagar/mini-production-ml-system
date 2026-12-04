# Mini Production ML System — Real-Time Card Fraud Detection

ML Model Engineering assignment (BITS Pilani WILP) — Jyotsana Nagar, 2025em1200171

An end-to-end fraud scoring system: leak-free temporal split → class-weighted LightGBM with
cost-based threshold → serialized pipeline → FastAPI service with schema validation and a
3-level fallback chain → batch CLI → latency/throughput benchmarks → drift monitoring.

| | |
|---|---|
| Data | [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB, ODbL) — 284,807 transactions, 0.17% fraud |
| Model | LightGBM, `scale_pos_weight` ≈ 22, threshold 0.585 = middle of the minimum-cost plateau on validation |
| Test result (newest 20% of time) | PR-AUC **0.792**, precision **0.809**, recall **0.743**, cost €2,898 vs €8,468 with no model |
| API latency (2 vCPU) | p50 **5.5 ms**, p95 **7.2 ms**, p99 **10.0 ms** end-to-end |
| Batch CLI | ~**37,000-39,000** records/s |

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.txt          pinned dependencies
├── Dockerfile / Makefile     optional container + shortcuts
├── data/                     dataset is downloaded here by src/data_pipeline.py (not committed)
├── artifacts/                serialized pipelines, threshold + metadata, drift reference
├── src/
│   ├── config.py             paths, features, split fractions, business costs
│   ├── features.py           stateless feature engineering + fitted preprocessing (imputer, clipper, scaler)
│   ├── data_pipeline.py      download + checksum, de-duplication, strict time-cutoff split
│   ├── train.py              baselines, LightGBM grid + early stopping, threshold tuning, export
│   └── evaluate.py           test metrics, PR curves, confusion matrix
├── serving/
│   ├── app.py                FastAPI: /health, /predict, /predict/batch, /metrics
│   ├── schemas.py            Pydantic request/response schemas
│   ├── model_service.py      inference core + fallback chain (LightGBM → LogReg → rule → 503)
│   ├── predict_batch.py      batch scoring CLI
│   ├── benchmark.py          p50/p95/p99 latency + throughput profiling
│   └── robustness_check.py   edge-case payloads → actual API behaviour
├── monitoring/drift.py       PSI + KS feature drift, score drift, flag-rate check, retrain trigger
├── tests/test_api.py         21 tests: schemas, inference integrity, robustness, fallbacks
└── reports/                  metrics, plots and logs produced by the scripts above
```

## Quickstart

```bash
git clone https://github.com/<your-username>/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_pipeline      # downloads data (~100 MB), verifies MD5, writes the temporal split summary
python -m src.train              # ~3 min: baselines + LightGBM grid, exports artifacts/
python -m src.evaluate           # test-set metrics -> reports/test_metrics.json + plots
pytest -q                        # 21 tests
```

The trained artifacts are committed, so the API and batch CLI work right after `pip install`
(the batch example needs `python -m src.data_pipeline` once to create `data/unseen_transactions.csv`).

## Online scoring (FastAPI)

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_id": "txn_000123", "Time": 150000, "Amount": 149.62,
  "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V14": -0.31, "V17": 0.21
}'
# missing V-features are imputed and reported in "warnings"

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"transaction_id": "bad", "Time": 1, "Amount": "abc"}'
# -> 422 {"error": "invalid_payload", "details": [{"field": "Amount", ...}]}

curl http://localhost:8000/metrics          # request/error/fallback counters + latency percentiles
```

Interactive docs: http://localhost:8000/docs

## Batch scoring (CLI)

```bash
python -m serving.predict_batch --input data/unseen_transactions.csv \
                                --output outputs/scored_unseen.csv --chunk-size 50000
```

## Profiling, robustness, drift

```bash
python -m serving.benchmark --n 2000      # starts uvicorn, measures latency/throughput -> reports/benchmark.json
python -m serving.robustness_check        # edge cases -> reports/robustness.json
python -m monitoring.drift                # PSI/KS drift report -> reports/drift_report.json
FORCE_PRIMARY_FAILURE=1 uvicorn serving.app:app   # run the API on its fallback path (testing only)
```

## Docker (optional)

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```
