"""
Pydantic request / response schemas for the fraud scoring API.

Validation policy
  * Unknown fields          -> rejected (extra="forbid"), catches typos like "amout"
  * Wrong types / strings   -> rejected with a 422 and the offending field
  * NaN / Infinity          -> rejected (not valid JSON numbers for a model)
  * Negative Time / Amount  -> rejected
  * V1-V28 missing or null  -> ACCEPTED, imputed with the training median and
                               reported in `warnings` (partial upstream data
                               should not block a payment)
  * Values far outside the training range -> accepted, clipped by the model
                               pipeline and reported in `warnings`
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

PCA_FIELDS = {f"V{i}": (Optional[float], Field(default=None, description=f"PCA component {i}"))
              for i in range(1, 29)}

_TransactionBase = create_model(
    "_TransactionBase",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    transaction_id=(str, Field(..., min_length=1, max_length=64, description="Caller's record ID")),
    Time=(float, Field(..., ge=0, description="Seconds since start of the observation window")),
    Amount=(float, Field(..., ge=0, le=1_000_000, description="Transaction amount in EUR")),
    **PCA_FIELDS,
)


class Transaction(_TransactionBase):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False,
        json_schema_extra={"example": {"transaction_id": "txn_000123", "Time": 150000.0,
                                       "Amount": 149.62, **{f"V{i}": 0.0 for i in range(1, 29)}}})


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: List[Transaction] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    decision: Literal["APPROVE", "REVIEW"]
    threshold: float
    model_used: Literal["primary_lightgbm", "fallback_logreg", "fallback_rule"]
    model_version: str
    warnings: List[str] = []


class BatchResponse(BaseModel):
    predictions: List[Prediction]
    count: int
    latency_ms: float


class Health(BaseModel):
    status: Literal["ok", "degraded", "down"]
    model_version: str
    primary_loaded: bool
    fallback_loaded: bool
    uptime_seconds: float
