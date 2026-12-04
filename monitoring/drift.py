"""
Drift monitoring job (run daily / per batch in production).

Compares a CURRENT window of production inputs with the TRAINING reference
sample (artifacts/reference_sample.csv.gz) and reports, per feature:
  * PSI  (Population Stability Index, 10 quantile bins from the reference)
  * KS   (two-sample Kolmogorov-Smirnov statistic and p-value)
plus prediction drift (PSI of the model score) and the flag rate.

Alert policy (also in the report):
  PSI < 0.10              stable
  0.10 <= PSI < 0.25      WARN   - investigate, watch next windows
  PSI >= 0.25             ALERT  - page on-call; retrain if it persists
  missing rate >= 2%      ALERT(missing) - upstream data pipeline problem
  KS: D >= 0.10 and p < 0.01  -> counted as a significant shift
  Feature-level ALERTs open an investigation ticket; they do NOT retrain on
  their own (on this dataset many PCA features shift day-to-day while the
  model's precision/recall stays stable - retraining on every raw shift would
  be alert fatigue).
  Retraining trigger: score PSI >= 0.25, or flag rate outside [0.5x, 2x] of
  the reference, or (once chargeback labels arrive) PR-AUC drops > 10%.

Run:  python -m monitoring.drift                    (demo: test window + simulated drift)
      python -m monitoring.drift --current file.csv (any CSV with raw features)
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
ART, REPORT = ROOT / "artifacts", ROOT / "reports"
PSI_WARN, PSI_ALERT, KS_D, KS_P = 0.10, 0.25, 0.10, 0.01
MISSING_ALERT = 0.02          # > 2% nulls in a feature = upstream data problem


def to_monitored(df):
    """Monitor time-of-day instead of raw Time (raw Time always 'drifts')."""
    out = df.drop(columns=[c for c in ("Time", "transaction_id", "Class") if c in df.columns]).copy()
    out["hour_of_day"] = (df["Time"] % 86400) / 3600
    return out


def psi(ref, cur, bins=10, eps=1e-4):
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    c = np.histogram(cur, edges)[0] / max(len(cur), 1) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def level(p):
    return "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN else "ok"


def drift_report(ref_raw, cur_raw, model, threshold, hour_matched=False):
    if hour_matched:
        ref_raw = hour_matched_reference(ref_raw, cur_raw)
    ref, cur = to_monitored(ref_raw), to_monitored(cur_raw)
    if hour_matched:
        ref, cur = ref.drop(columns="hour_of_day"), cur.drop(columns="hour_of_day")
    rows = []
    for c in ref.columns:
        p = psi(ref[c].to_numpy(float), cur[c].to_numpy(float))
        d, pv = ks_2samp(ref[c].dropna(), cur[c].dropna())
        rows.append({"feature": c, "psi": round(p, 4), "ks_d": round(float(d), 4), "ks_p": float(pv),
                     "missing_rate": round(float(cur[c].isna().mean()), 4),
                     "status": "ALERT(missing)" if cur[c].isna().mean() >= MISSING_ALERT else level(p),
                     "ks_significant": bool(d >= KS_D and pv < KS_P)})
    feats = pd.DataFrame(rows).sort_values("psi", ascending=False)
    s_ref, s_cur = model.predict_proba(ref_raw)[:, 1], model.predict_proba(cur_raw)[:, 1]
    score_psi = psi(np.log10(s_ref + 1e-7), np.log10(s_cur + 1e-7))
    flag_ref, flag_cur = float((s_ref >= threshold).mean()), float((s_cur >= threshold).mean())
    n_alert = int(feats.status.str.startswith("ALERT").sum())
    retrain = (score_psi >= PSI_ALERT
               or not (0.5 * flag_ref <= flag_cur <= 2 * flag_ref if flag_ref > 0 else True))
    return feats, {"reference_rows": int(len(ref_raw)), "hour_matched": hour_matched,
                   "features_alert": n_alert, "features_warn": int((feats.status == "WARN").sum()),
                   "score_psi": round(score_psi, 4), "flag_rate_reference": round(flag_ref, 5),
                   "flag_rate_current": round(flag_cur, 5), "retrain_recommended": bool(retrain)}


def hour_matched_reference(ref, cur):
    """Seasonality-aware baseline: keep only reference rows from the same hours
    of the day as the current window. Card traffic has a strong daily cycle, so
    comparing an evening window with a whole-day reference raises false alarms."""
    hours_cur = set(((cur["Time"] % 86400) // 3600).astype(int))
    mask = ((ref["Time"] % 86400) // 3600).astype(int).isin(hours_cur)
    return ref[mask]


def simulate_drift(df, seed=0):
    """A realistic bad day: amounts inflate 60% (new merchant mix), two upstream
    features shift, and 5% of V-values go missing after an upstream bug."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["Amount"] = d["Amount"] * 1.6
    d["V4"] = d["V4"] + 0.8
    d["V12"] = d["V12"] * 1.5
    for c in ("V1", "V2", "V3"):
        d.loc[rng.random(len(d)) < 0.05, c] = np.nan
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path)
    a = ap.parse_args()
    meta = json.loads((ART / "metadata.json").read_text())
    model = joblib.load(ART / meta["primary"]["file"])
    ref = pd.read_csv(ART / "reference_sample.csv.gz")
    windows = {}
    if a.current:
        windows["current"] = (pd.read_csv(a.current), True)
    else:
        test = pd.read_csv(ROOT / "data" / "unseen_transactions.csv")
        windows["1_natural_vs_whole_day_reference"] = (test, False)
        windows["2_natural_vs_hour_matched_reference"] = (test, True)
        windows["3_simulated_drift_vs_hour_matched_reference"] = (simulate_drift(test), True)
        # window-over-window: yesterday's production window is the reference
        windows["4_simulated_drift_vs_previous_window"] = (simulate_drift(test), "previous")
    out = {}
    for name, (cur, hm) in windows.items():
        if hm == "previous":
            feats, summ = drift_report(test, cur, model, meta["primary"]["threshold"])
        else:
            feats, summ = drift_report(ref, cur, model, meta["primary"]["threshold"], hour_matched=hm)
        out[name] = {"summary": summ, "top_features": feats.head(8).to_dict(orient="records")}
        print(f"\n=== {name}: {len(cur):,} rows ===")
        print(json.dumps(summ))
        print(feats.head(8).to_string(index=False))
        out[name]["all_features"] = feats.to_dict(orient="records")
    REPORT.mkdir(exist_ok=True)
    (REPORT / "drift_report.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
