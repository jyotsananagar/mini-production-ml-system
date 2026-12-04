"""
Sends edge-case payloads to the API (in-process TestClient) and records the
actual HTTP status and behaviour -> reports/robustness.json (table in the report).

Run:  python -m serving.robustness_check
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

import serving.app as api

ROOT = Path(__file__).resolve().parents[1]


def base(**over):
    t = {"transaction_id": "edge", "Time": 150000.0, "Amount": 42.5, **{f"V{i}": 0.1 for i in range(1, 29)}}
    t.update(over)
    return t


def without(*keys, **over):
    t = base(**over)
    for k in keys:
        t.pop(k)
    return t


CASES = [
    ("Valid transaction", base()),
    ("3 PCA features missing / null", without("V4", "V9", V7=None)),
    ("All 28 PCA features missing", without(*[f"V{i}" for i in range(1, 29)])),
    ("Extreme outlier V14 = -1e9", base(V14=-1e9)),
    ("Amount = 999,999 (max allowed)", base(Amount=999_999)),
    ("Amount = 2,000,000 (above limit)", base(Amount=2_000_000)),
    ("Negative Amount", base(Amount=-10)),
    ("Amount as text 'abc'", base(Amount="abc")),
    ("Amount as numeric string '42.5'", base(Amount="42.5")),
    ("Required field Time missing", without("Time")),
    ("Unknown field 'amout'", base(amout=5)),
    ("Infinity in V3", base(V3="Infinity")),
    ("Empty transaction_id", base(transaction_id="")),
    ("Body is not JSON", None),
]


def main():
    rows = []
    with TestClient(api.app) as c:
        for name, payload in CASES:
            if payload is None:
                r = c.post("/predict", content=b"<xml/>", headers={"content-type": "application/json"})
            else:
                r = c.post("/predict", json=payload)
            b = r.json()
            if r.status_code == 200:
                outcome = f"scored by {b['model_used']}, p={b['fraud_probability']:.2e}, decision={b['decision']}"
                if b["warnings"]:
                    outcome += f"; warning: {b['warnings'][-1][:70]}"
            else:
                d = b.get("details", [{}])[0] if isinstance(b.get("details"), list) else {}
                outcome = f"rejected: {d.get('field', '')} - {d.get('problem', b)}"[:120]
            rows.append({"case": name, "status": r.status_code, "outcome": outcome})
            print(f"{r.status_code}  {name:<38} {outcome}")
    (ROOT / "reports" / "robustness.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
