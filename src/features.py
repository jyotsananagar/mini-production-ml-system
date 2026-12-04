"""
Feature engineering and preprocessing.

Everything with state (imputer medians, clipping bounds, scaler mean/std) is a
scikit-learn transformer, so it is fitted ONLY on the training partition inside
the Pipeline and merely applied to validation, test and inference data.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import RAW_FEATURES

SECONDS_PER_DAY = 86_400


def engineer(df: pd.DataFrame) -> np.ndarray:
    """Stateless feature engineering (row by row, no fitted values -> no leakage).

    - Time is 'seconds since the first transaction in the dump'. Its absolute
      value would not generalise to new days, so only the time of day is kept,
      encoded cyclically (23:59 is close to 00:00).
    - Amount is heavily right-skewed, so log1p is used.
    Implemented on a NumPy array (one conversion instead of one per column):
    this cut single-request preprocessing time by ~4x, see report section 5.
    """
    raw = df.reindex(columns=RAW_FEATURES)
    if any(dt == object for dt in raw.dtypes):          # strings from messy inputs -> NaN
        raw = raw.apply(pd.to_numeric, errors="coerce")
    a = raw.to_numpy(dtype=float)
    hour = (a[:, 0] % SECONDS_PER_DAY) / 3600.0
    return np.column_stack([
        a[:, 1:29],                                     # V1..V28
        np.log1p(np.clip(a[:, 29], 0, None)),           # log_amount
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
    ])


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clips each feature to [q_low, q_high] learned on the TRAINING data.

    Protects the model from extreme outliers at inference time (e.g. a
    corrupted sensor value of 1e9) without changing typical values.
    """

    def __init__(self, low=0.0005, high=0.9995, margin=0.5):
        self.low, self.high, self.margin = low, high, margin

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        lo = np.nanquantile(X, self.low, axis=0)
        hi = np.nanquantile(X, self.high, axis=0)
        span = hi - lo
        self.lower_ = lo - self.margin * span
        self.upper_ = hi + self.margin * span
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def build_preprocessor(scale: bool = True) -> Pipeline:
    """engineer -> median imputation -> outlier clipping -> (optional) scaling."""
    steps = [
        ("engineer", FunctionTransformer(engineer, validate=False)),
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)
