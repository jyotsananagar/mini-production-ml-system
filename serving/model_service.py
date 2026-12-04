"""
Inference core shared by the REST API (app.py) and the batch CLI (predict_batch.py).

Fallback chain (graceful degradation):
    1. primary LightGBM pipeline
    2. if it fails to load or raises at scoring time -> class-weighted logistic regression
    3. if that also fails -> interpretable single-feature rule from rule.json
       (pure Python/NumPy, no ML library needed)
    4. if even that fails -> the caller returns a clear 503 error
Every response says which model produced it, so degraded traffic is visible.
"""
import json
import logging
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
warnings.filterwarnings("ignore", message=".*feature names.*")
log = logging.getLogger("model_service")


class ScoringError(RuntimeError):
    pass


class ModelService:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.dir = Path(artifact_dir)
        self.meta = json.loads((self.dir / "metadata.json").read_text())
        self.profile = json.loads((self.dir / "reference_profile.json").read_text())
        self.features = self.meta["raw_features"]
        self.version = self.meta["model_version"]
        self.rule = self.meta["rule"]
        self.primary = self._load(self.meta["primary"]["file"])
        self.fallback = self._load(self.meta["fallback"]["file"])
        self.started = time.time()
        # fault injection for testing the fallback path (never set in production)
        self.force_primary_failure = os.getenv("FORCE_PRIMARY_FAILURE") == "1"

    def _load(self, fname):
        try:
            return joblib.load(self.dir / fname)
        except Exception as e:                      # corrupted / missing artifact
            log.error("could not load %s: %s", fname, e)
            return None

    @property
    def status(self):
        if self.primary is not None and not self.force_primary_failure:
            return "ok"
        return "degraded" if (self.fallback is not None or self.rule) else "down"

    # ------------------------------------------------------------------ input checks
    def input_warnings(self, df: pd.DataFrame):
        """Per-row list of data-quality warnings (missing values, out of range)."""
        out = [[] for _ in range(len(df))]
        miss = df[self.features].isna()
        for i, row_missing in enumerate(miss.to_numpy()):
            if row_missing.any():
                cols = [c for c, m in zip(self.features, row_missing) if m]
                out[i].append(f"{len(cols)} missing feature(s) imputed with training median: "
                              f"{','.join(cols[:5])}{'...' if len(cols) > 5 else ''}")
        for c in self.features:
            lo, hi = self.profile[c]["min"], self.profile[c]["max"]
            if c == "Time":
                continue                             # only time-of-day is used
            x = df[c].to_numpy(dtype=float)
            bad = np.where((x < lo - 3 * abs(lo)) | (x > hi + 3 * abs(hi)))[0]
            for i in bad:
                out[i].append(f"{c}={x[i]:.4g} far outside training range [{lo:.4g}, {hi:.4g}]; value clipped")
        return out

    # ------------------------------------------------------------------ scoring
    def _rule_proba(self, df):
        v = pd.to_numeric(df[self.rule["feature"]], errors="coerce").fillna(0).to_numpy()
        return 1 / (1 + np.exp(v - self.rule["threshold"]))

    def score(self, df: pd.DataFrame):
        """Returns (probabilities, threshold, model_used). Vectorised over rows."""
        df = df.reindex(columns=self.features)
        if any(dt == object for dt in df.dtypes):
            df = df.apply(pd.to_numeric, errors="coerce")
        attempts = [
            ("primary_lightgbm", self.primary, self.meta["primary"]["threshold"]),
            ("fallback_logreg", self.fallback, self.meta["fallback"]["threshold"]),
        ]
        for name, model, thr in attempts:
            if model is None or (name == "primary_lightgbm" and self.force_primary_failure):
                continue
            try:
                p = model.predict_proba(df)[:, 1]
                if not np.all(np.isfinite(p)):
                    raise ValueError("non-finite probability")
                if name != "primary_lightgbm":
                    log.warning("serving with %s", name)
                return p, thr, name
            except Exception as e:
                log.exception("%s failed: %s", name, e)
        try:
            return self._rule_proba(df), 0.5, "fallback_rule"
        except Exception as e:
            raise ScoringError(f"all scoring paths failed: {e}") from e
