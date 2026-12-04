"""
Batch scoring CLI (offline path): score a CSV of unseen transactions.

  python -m serving.predict_batch --input data/unseen_transactions.csv \
                                  --output outputs/scored.csv --chunk-size 50000

* validates the input columns (fails fast with a clear message if any are missing)
* scores in vectorised chunks using the same ModelService + fallback chain as the API
* writes transaction_id, fraud_probability, is_fraud, model_used (+ warnings)
* logs progress, throughput (records/s) and a run summary
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from serving.model_service import ModelService, ScoringError

log = logging.getLogger("predict_batch")


def run(inp: Path, out: Path, chunk_size: int, id_col: str = "transaction_id"):
    svc = ModelService()
    log.info("model %s loaded, status=%s", svc.version, svc.status)
    header = pd.read_csv(inp, nrows=0).columns
    missing = [c for c in svc.features if c not in header]
    if missing:
        log.error("input is missing required columns: %s", missing)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, n, flagged, fallback, warned, first = time.perf_counter(), 0, 0, 0, 0, True
    for chunk in pd.read_csv(inp, chunksize=chunk_size):
        if id_col not in chunk.columns:
            chunk[id_col] = [f"row_{n + i}" for i in range(len(chunk))]
        try:
            proba, thr, used = svc.score(chunk)
        except ScoringError as e:
            log.error("chunk starting at row %d could not be scored: %s", n, e)
            return 3
        warn = svc.input_warnings(chunk.reindex(columns=svc.features).apply(pd.to_numeric, errors="coerce"))
        res = pd.DataFrame({id_col: chunk[id_col].to_numpy(), "fraud_probability": proba.round(6),
                            "is_fraud": (proba >= thr).astype(int), "model_used": used,
                            "warnings": ["; ".join(w) for w in warn]})
        res.to_csv(out, mode="w" if first else "a", header=first, index=False)
        first = False
        n += len(res); flagged += int(res["is_fraud"].sum())
        fallback += len(res) if used != "primary_lightgbm" else 0
        warned += int((res["warnings"] != "").sum())
        log.info("scored %d rows so far (%.0f rows/s)", n, n / (time.perf_counter() - t0))
    secs = time.perf_counter() - t0
    summary = {"input": str(inp), "output": str(out), "rows": n, "flagged": flagged,
               "rows_with_warnings": warned, "fallback_rows": fallback,
               "seconds": round(secs, 3), "throughput_rows_per_s": round(n / secs, 1)}
    log.info("done: %s", json.dumps(summary))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args()
    sys.exit(run(a.input, a.output, a.chunk_size))
