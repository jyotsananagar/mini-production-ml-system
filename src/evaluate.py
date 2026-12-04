"""
Final, one-time evaluation on the untouched TEST partition (newest 20% of time).

Metrics and why:
  PR-AUC (average precision) - main ranking metric; with 0.13% fraud, ROC-AUC
      looks great for almost any model, PR-AUC does not hide the false alarms.
  Recall @ Precision >= 0.80 - "how much fraud can we catch if at most 1 in 5
      alerts may be a false alarm" (analyst capacity).
  Precision / Recall / F1 / F1-macro at the deployed threshold.
  Business cost (EUR) - missed fraud amount + chargeback fee + review cost of
      false alarms; the quantity the threshold was tuned to minimise.

Run:  python -m src.evaluate
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)

from src.config import ARTIFACT_DIR, REPORT_DIR, TARGET, RAW_FEATURES
from src.data_pipeline import make_splits
from src.train import business_cost, rule_score

warnings.filterwarnings("ignore", message=".*feature names.*")


def recall_at_precision(y, p, min_precision=0.80):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def evaluate_model(name, y, proba, threshold, amount):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"model": name, "pr_auc": float(average_precision_score(y, proba)),
            "roc_auc": float(roc_auc_score(y, proba)) if len(set(proba)) > 1 else 0.5,
            "recall_at_p80": recall_at_precision(y, proba),
            "threshold": float(threshold),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)),
            "f1": float(f1_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "cost_eur": business_cost(y, pred, amount)}


def main():
    _, _, test = make_splits()
    X, y, amount = test[RAW_FEATURES], test[TARGET].to_numpy(), test["Amount"].to_numpy()
    meta = json.loads((ARTIFACT_DIR / "metadata.json").read_text())
    lgbm = joblib.load(ARTIFACT_DIR / meta["primary"]["file"])
    logreg = joblib.load(ARTIFACT_DIR / meta["fallback"]["file"])

    scores = {
        "Dummy (prior)": (np.full(len(y), meta["train_fraud_rate"]), 0.5),
        f"Rule ({meta['rule']['feature']} < {meta['rule']['threshold']:.2f})": (rule_score(X, meta["rule"]), 0.5),
        "Logistic regression (class-weighted)": (logreg.predict_proba(X)[:, 1], meta["fallback"]["threshold"]),
        "LightGBM (class-weighted)": (lgbm.predict_proba(X)[:, 1], meta["primary"]["threshold"]),
    }
    rows = [evaluate_model(n, y, p, t, amount) for n, (p, t) in scores.items()]
    no_model_cost = business_cost(y, np.zeros_like(y), amount)
    out = {"test_rows": int(len(y)), "test_fraud": int(y.sum()),
           "no_model_cost_eur": no_model_cost, "models": rows}
    (REPORT_DIR / "test_metrics.json").write_text(json.dumps(out, indent=2))

    # ---- plots
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n, (p, _) in scores.items():
        if n.startswith("Dummy"):
            continue
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{n.split(' (')[0]} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), ls="--", c="grey", lw=1, label=f"Prior ({y.mean():.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curves (test set)")
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REPORT_DIR / "pr_curves.png", dpi=160); plt.close()

    best = rows[-1]
    cm = np.array([[best["tn"], best["fp"]], [best["fn"], best["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(np.log1p(cm), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=11,
                color="white" if np.log1p(v) > np.log1p(cm).max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"LightGBM @ threshold {best['threshold']:.3f}", fontsize=10)
    plt.tight_layout(); plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160); plt.close()

    tr = json.loads((REPORT_DIR / "train_results.json").read_text())["threshold_curve"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    t, c = np.array(tr["thresholds"]), np.array(tr["costs"])
    o = np.argsort(t); ax.plot(t[o], c[o], c="#2F5597")
    ax.axvline(meta["primary"]["threshold"], ls="--", c="#C00000", lw=1)
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Validation cost (EUR)")
    ax.set_title("Threshold tuning on the validation set"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REPORT_DIR / "threshold_cost.png", dpi=160); plt.close()

    print(f"Test: {len(y):,} transactions, {int(y.sum())} fraud. Cost with no model: EUR {no_model_cost:,.2f}")
    hdr = f"{'model':<40}{'PR-AUC':>8}{'R@P80':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'F1mac':>7}{'FP':>6}{'FN':>5}{'Cost':>10}"
    print(hdr)
    for r in rows:
        print(f"{r['model'][:39]:<40}{r['pr_auc']:>8.3f}{r['recall_at_p80']:>7.3f}{r['precision']:>7.3f}"
              f"{r['recall']:>7.3f}{r['f1']:>7.3f}{r['f1_macro']:>7.3f}{r['fp']:>6}{r['fn']:>5}{r['cost_eur']:>10.0f}")


if __name__ == "__main__":
    main()
