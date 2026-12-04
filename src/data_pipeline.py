"""
Ingestion, cleaning and leak-free temporal split.

Dataset: "Credit Card Fraud Detection" (ULB Machine Learning Group, Kaggle,
license ODbL). 284,807 card transactions over two days in Sept 2013, of which
492 (0.17%) are fraud. V1-V28 are PCA components (anonymised), plus Time
(seconds since first transaction) and Amount (EUR).

Run:  python -m src.data_pipeline
"""
import hashlib
import json
import logging
import urllib.request

import pandas as pd

from src.config import (RAW_CSV, DATA_DIR, TARGET, ID_COL, RAW_FEATURES,
                        TRAIN_FRAC, VAL_FRAC, REPORT_DIR)

log = logging.getLogger("data_pipeline")

DATA_URL = ("https://raw.githubusercontent.com/nsethi31/"
            "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv")
EXPECTED_MD5 = "61b475b2696ec29b4f9acac60c29ecae"


def fetch(force: bool = False):
    """Download the CSV (mirror of the Kaggle file) and verify its checksum."""
    if RAW_CSV.exists() and not force:
        return RAW_CSV
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, RAW_CSV)
    md5 = hashlib.md5(RAW_CSV.read_bytes()).hexdigest()
    if md5 != EXPECTED_MD5:
        raise ValueError(f"Checksum mismatch: {md5}")
    return RAW_CSV


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(fetch())
    n0 = len(df)
    missing_cols = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    df = df.drop_duplicates()                       # exact duplicate rows (1,081)
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df.insert(0, ID_COL, [f"txn_{i:06d}" for i in range(len(df))])
    log.info("Loaded %d rows, dropped %d exact duplicates", len(df), n0 - len(df))
    return df


def temporal_split(df: pd.DataFrame):
    """Strict time-cutoff split: train = oldest 60%, val = next 20%,
    test = newest 20%. Cut-offs are time stamps, so no second is shared
    between partitions and the model never sees the future (no look-ahead).
    Stratification is NOT used: it would shuffle time. The fraud rate per
    split is reported instead."""
    t1 = df["Time"].quantile(TRAIN_FRAC)
    t2 = df["Time"].quantile(TRAIN_FRAC + VAL_FRAC)
    train = df[df["Time"] < t1]
    val = df[(df["Time"] >= t1) & (df["Time"] < t2)]
    test = df[df["Time"] >= t2]
    assert train["Time"].max() < val["Time"].min() <= val["Time"].max() < test["Time"].min()
    return train, val, test, (float(t1), float(t2))


def split_summary(parts, cutoffs):
    rows = []
    for name, d in parts.items():
        rows.append({"split": name, "rows": int(len(d)), "fraud": int(d[TARGET].sum()),
                     "fraud_rate_pct": round(100 * d[TARGET].mean(), 3),
                     "time_from_h": round(d["Time"].min() / 3600, 2),
                     "time_to_h": round(d["Time"].max() / 3600, 2)})
    return {"cutoffs_seconds": cutoffs, "splits": rows}


def make_splits():
    df = load_clean()
    train, val, test, cutoffs = temporal_split(df)
    summary = split_summary({"train": train, "val": val, "test": test}, cutoffs)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    # unseen data for the batch CLI / benchmarks: test features WITHOUT the label
    test.drop(columns=[TARGET]).to_csv(DATA_DIR / "unseen_transactions.csv", index=False)
    return train, val, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tr, va, te = make_splits()
    print(json.dumps(json.loads((REPORT_DIR / "split_summary.json").read_text()), indent=2))
