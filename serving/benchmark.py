"""
Empirical latency / throughput profiling.

Starts the real API with uvicorn in a subprocess and measures, over real
(unseen test) transactions:
  A. single /predict, sequential, keep-alive client       -> p50/p95/p99
  B. single /predict, 8 concurrent clients                -> p50/p95/p99 + req/s
  C. /predict/batch with 100 transactions per request     -> latency + records/s
  D. single /predict on the FALLBACK path (primary forced to fail)
  E. model-only scoring time in-process (no HTTP), to separate model vs web overhead
  F. batch CLI throughput (records/s) for several chunk sizes

Run:  python -m serving.benchmark  [--n 2000]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def pct(ms):
    a = np.asarray(ms)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def start_server(port, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port),
                          "--log-level", "warning", "--no-access-log"],
                         cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.2)
    p.kill()
    raise RuntimeError("server did not start")


def single_requests(url, payloads):
    lat = []
    with httpx.Client(base_url=url, timeout=10) as c:
        for p in payloads[:50]:                      # warm-up, not measured
            c.post("/predict", json=p)
        for p in payloads:
            t = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - t) * 1000)
            assert r.status_code == 200
    return lat


def concurrent_requests(url, payloads, workers=8):
    chunks = [payloads[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda ch: single_requests(url, ch), chunks))
    wall = time.perf_counter() - t0
    lat = [x for r in res for x in r]
    return lat, len(lat) / wall


def main(n):
    REPORT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "unseen_transactions.csv").sample(n, random_state=7)
    payloads = json.loads(df.to_json(orient="records"))
    out = {"requests_per_test": n, "machine": f"{os.cpu_count()} vCPU, Python {sys.version.split()[0]}"}

    srv = start_server(8765)
    try:
        url = "http://127.0.0.1:8765"
        lat_a = single_requests(url, payloads)
        out["A_single_sequential_ms"] = pct(lat_a)
        lat, rps = concurrent_requests(url, payloads, 8)
        out["B_single_8_concurrent_ms"] = {**pct(lat), "requests_per_s": round(rps, 1)}
        lat_b, recs = [], 0
        with httpx.Client(base_url=url, timeout=30) as c:
            for i in range(0, n, 100):
                body = {"transactions": payloads[i:i + 100]}
                t = time.perf_counter(); r = c.post("/predict/batch", json=body)
                lat_b.append((time.perf_counter() - t) * 1000); recs += r.json()["count"]
        out["C_batch100_ms"] = {**pct(lat_b), "records_per_s": round(recs / (sum(lat_b) / 1000), 1)}
    finally:
        srv.terminate(); srv.wait()

    srv = start_server(8766, {"FORCE_PRIMARY_FAILURE": "1"})
    try:
        out["D_fallback_logreg_sequential_ms"] = pct(single_requests("http://127.0.0.1:8766", payloads[:1000]))
    finally:
        srv.terminate(); srv.wait()

    from serving.model_service import ModelService
    svc = ModelService()
    rows = df.drop(columns=["transaction_id"])
    lat_m = []
    for i in range(min(n, 1000)):
        r = rows.iloc[[i]]
        t = time.perf_counter(); svc.score(r); lat_m.append((time.perf_counter() - t) * 1000)
    out["E_model_only_single_row_ms"] = pct(lat_m)

    from serving.predict_batch import run
    import logging
    logging.disable(logging.INFO)
    cli = {}
    for cs in (1_000, 10_000, 50_000):
        t = time.perf_counter()
        run(ROOT / "data" / "unseen_transactions.csv", ROOT / "outputs" / f"bench_{cs}.csv", cs)
        secs = time.perf_counter() - t
        cli[str(cs)] = round(56_746 / secs, 1)
        (ROOT / "outputs" / f"bench_{cs}.csv").unlink()
    out["F_batch_cli_records_per_s_by_chunk"] = cli

    (REPORT / "benchmark.json").write_text(json.dumps(out, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    a = np.array(lat_a)
    ax.hist(a[a < np.percentile(a, 99.5)], bins=60, color="#2F5597")
    for q, c in (("p50", "#548235"), ("p95", "#BF9000"), ("p99", "#C00000")):
        v = out["A_single_sequential_ms"][q]
        ax.axvline(v, color=c, ls="--", lw=1); ax.text(v, ax.get_ylim()[1] * 0.9, f" {q}={v:.1f}ms", color=c, fontsize=8)
    ax.set_xlabel("End-to-end request latency (ms)"); ax.set_ylabel("Requests")
    ax.set_title("POST /predict latency, sequential"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REPORT / "latency_hist.png", dpi=160); plt.close()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    main(ap.parse_args().n)
