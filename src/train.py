"""
Model training, threshold tuning and artifact export.

  baseline 0 : prior (dummy) model          - what you get with no model
  baseline 1 : single-feature rule          - interpretable heuristic, also the
                                              last-resort fallback in serving
  baseline 2 : logistic regression          - class-weighted linear model, also
                                              the first fallback in serving
  main model : LightGBM, class-weighted loss (scale_pos_weight), early stopping
               on the validation PR-AUC, decision threshold chosen on the
               validation set by minimising expected business cost.

The test partition is NOT touched here (see evaluate.py).

Run:  python -m src.train
"""
import json
import logging
import time
import warnings
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline

from src.config import (ARTIFACT_DIR, REPORT_DIR, TARGET, RAW_FEATURES, PCA_FEATURES,
                        FP_REVIEW_COST, FN_EXTRA_COST, RANDOM_STATE, MODEL_VERSION)
from src.data_pipeline import make_splits
from src.features import build_preprocessor

log = logging.getLogger("train")
warnings.filterwarnings("ignore", message=".*eval_set.*")   # LightGBM 4.7 API rename notice
warnings.filterwarnings("ignore", message=".*feature names.*")


# ---------------------------------------------------------------- helpers
def business_cost(y_true, y_pred, amount):
    """Missed fraud costs the transaction amount + chargeback handling;
    a false alarm costs an analyst review."""
    y_true, y_pred, amount = map(np.asarray, (y_true, y_pred, amount))
    fn = (y_true == 1) & (y_pred == 0)
    fp = (y_true == 0) & (y_pred == 1)
    return float((amount[fn] + FN_EXTRA_COST).sum() + FP_REVIEW_COST * fp.sum())


def tune_threshold(y_true, proba, amount, tolerance=0.02):
    """Pick a probability cut-off by validation cost.

    The cost curve is very flat over a wide range of thresholds, and the single
    arg-min can sit right next to a cliff (a few more missed frauds). To be
    robust to sampling noise we take every threshold whose cost is within
    `tolerance` (2%) of the minimum and use the MEDIAN of that plateau."""
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99),
                                     np.quantile(proba, np.linspace(0.99, 0.99999, 60))]))
    costs = [business_cost(y_true, (proba >= t).astype(int), amount) for t in grid]
    costs_a = np.array(costs)
    plateau = grid[costs_a <= costs_a.min() * (1 + tolerance)]
    thr = float(np.median(plateau))
    cost = business_cost(y_true, (proba >= thr).astype(int), amount)
    return thr, cost, list(map(float, grid)), costs


def fit_rule(X, y, candidates=("V14", "V17", "V12", "V10")):
    """Interpretable rule 'flag if <feature> < t', chosen on TRAIN by F1."""
    best = None
    for f in candidates:
        for t in np.quantile(X[f], np.linspace(0.0005, 0.02, 40)):
            f1 = f1_score(y, (X[f] < t).astype(int))
            if best is None or f1 > best["train_f1"]:
                best = {"feature": f, "threshold": float(t), "train_f1": float(f1)}
    return best


def rule_score(X, rule):
    """Pseudo-probability for the rule so it can be ranked for PR-AUC."""
    v = pd.to_numeric(X[rule["feature"]], errors="coerce").fillna(0).to_numpy()
    return 1 / (1 + np.exp(v - rule["threshold"]))      # 0.5 exactly at the threshold


def reference_profile(X_train: pd.DataFrame, n_bins=10):
    """Training-time distribution of every raw feature, used for drift (PSI)."""
    prof = {}
    for c in RAW_FEATURES:
        x = X_train[c].to_numpy(dtype=float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(x, bins=edges)
        prof[c] = {"edges": [e if np.isfinite(e) else None for e in edges.tolist()],
                   "proportions": (counts / counts.sum()).tolist(),
                   "mean": float(x.mean()), "std": float(x.std()),
                   "min": float(x.min()), "max": float(x.max())}
    return prof


# ---------------------------------------------------------------- main
def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    train, val, _ = make_splits()
    Xtr, ytr = train[RAW_FEATURES], train[TARGET].to_numpy()
    Xva, yva = val[RAW_FEATURES], val[TARGET].to_numpy()
    results = {}

    # ---- baseline 0: prior
    prior = float(ytr.mean())
    results["dummy_prior"] = {"val_pr_auc": float(average_precision_score(yva, np.full(len(yva), prior)))}

    # ---- baseline 1: rule
    rule = fit_rule(Xtr, ytr)
    pr_rule = rule_score(Xva, rule)
    results["rule"] = {**rule, "val_pr_auc": float(average_precision_score(yva, pr_rule)),
                       "val_f1": float(f1_score(yva, (pr_rule >= 0.5).astype(int)))}

    # ---- baseline 2: class-weighted logistic regression (scaled features)
    t0 = time.time()
    logreg = Pipeline([("pre", build_preprocessor(scale=True)),
                       ("model", LogisticRegression(class_weight="balanced", C=0.1,
                                                    max_iter=2000, random_state=RANDOM_STATE))])
    logreg.fit(Xtr, ytr)
    p_lr = logreg.predict_proba(Xva)[:, 1]
    thr_lr, cost_lr, *_ = tune_threshold(yva, p_lr, Xva["Amount"])
    results["logreg"] = {"val_pr_auc": float(average_precision_score(yva, p_lr)),
                         "threshold": thr_lr, "val_cost": cost_lr, "fit_seconds": round(time.time() - t0, 2)}

    # ---- main: LightGBM with class-weighted loss, small grid + early stopping
    pre = build_preprocessor(scale=False).fit(Xtr)          # fitted on TRAIN only
    Xtr_t, Xva_t = pre.transform(Xtr), pre.transform(Xva)  # val is only transformed
    neg_pos = (ytr == 0).sum() / (ytr == 1).sum()
    grid = [{"scale_pos_weight": w, "num_leaves": nl, "min_child_samples": mcs}
            for w in (1.0, float(np.sqrt(neg_pos)), float(neg_pos))
            for nl in (15, 31) for mcs in (20, 100)]
    trials = []
    best = None
    for params in grid:
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE,
                               verbose=-1, **params)
        m.fit(Xtr_t, ytr, eval_set=[(Xva_t, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        ap = float(average_precision_score(yva, m.predict_proba(Xva_t)[:, 1]))
        trials.append({**{k: round(v, 2) for k, v in params.items()}, "best_iter": int(m.best_iteration_),
                       "val_pr_auc": round(ap, 4)})
        log.info("trial %s -> val PR-AUC %.4f (iter %d)", params, ap, m.best_iteration_)
        if best is None or ap > best[0]:
            best = (ap, m, params)
    ap, lgbm, params = best
    p_lgb = lgbm.predict_proba(Xva_t)[:, 1]
    thr, cost, thr_grid, cost_curve = tune_threshold(yva, p_lgb, Xva["Amount"])
    results["lightgbm"] = {"val_pr_auc": ap, "threshold": thr, "val_cost": cost, "params": params,
                           "best_iteration": int(lgbm.best_iteration_)}
    results["no_model_val_cost"] = business_cost(yva, np.zeros_like(yva), Xva["Amount"])

    model = Pipeline([("pre", pre), ("model", lgbm)])

    # ---- export artifacts
    joblib.dump(model, ARTIFACT_DIR / "fraud_lgbm.joblib")
    joblib.dump(logreg, ARTIFACT_DIR / "fallback_logreg.joblib")
    (ARTIFACT_DIR / "rule.json").write_text(json.dumps(rule, indent=2))
    meta = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_features": RAW_FEATURES,
        "primary": {"file": "fraud_lgbm.joblib", "threshold": thr, "val_pr_auc": ap, "params": params},
        "fallback": {"file": "fallback_logreg.joblib", "threshold": thr_lr},
        "rule": rule,
        "train_fraud_rate": prior,
        "train_rows": int(len(Xtr)),
        "costs": {"fp_review": FP_REVIEW_COST, "fn_extra": FN_EXTRA_COST},
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    (ARTIFACT_DIR / "reference_profile.json").write_text(json.dumps(reference_profile(Xtr)))
    Xtr.sample(20000, random_state=RANDOM_STATE).to_csv(ARTIFACT_DIR / "reference_sample.csv.gz",
                                                       index=False, compression="gzip")

    (REPORT_DIR / "train_results.json").write_text(json.dumps(
        {"results": results, "trials": trials,
         "threshold_curve": {"thresholds": thr_grid, "costs": cost_curve}}, indent=2))
    print(json.dumps(results, indent=2))
    print(pd.DataFrame(trials).sort_values("val_pr_auc", ascending=False).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
