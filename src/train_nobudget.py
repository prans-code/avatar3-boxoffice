"""Train the no-budget twin model, for upcoming films whose budget TMDB does not list.

    python -I src/train_nobudget.py      (after train.py and dashboard.py)

Why: the main model learned from TMDB records as they are now, long after release.
In those records a missing budget mostly means a small film, so the main model reads
"no budget" as "small film". Before release, though, TMDB rarely lists a budget even
for the biggest films. This twin model never sees budget, so a missing budget cannot
mislead it. It uses the main model's LightGBM settings (not re-tuned), the same
time-ordered split and the same conformal 80% interval.

Writes models/forecaster_nobudget.json (trees for src/forecaster.py and the dashboard)
and models/results_nobudget.json (validation and test scores).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
from common import MODELS, TENTPOLE_BUDGET
from dashboard import export_model
from train import COVERAGE, feature_lists, lgb_frame, lgbm, load, metrics

DROP = ["log_budget_real", "budget_known"]


def conformal(lo, hi, yy):
    s = np.maximum(lo - yy, yy - hi)
    k = int(np.ceil((len(yy) + 1) * COVERAGE)) - 1
    return float(np.sort(s)[min(k, len(s) - 1)])


def main():
    res = json.loads((MODELS / "results.json").read_text(encoding="utf-8"))
    params = res["lightgbm_params"]
    df, _ = load()
    num, cat = feature_lists(df)
    num = [c for c in num if c not in DROP]
    cats = {c: sorted(df[c].dropna().unique()) for c in cat}
    X = lambda d: lgb_frame(d, num, cat, cats)
    y = lambda d: d.log_opening_real.values
    tr, va, te = (df[df.split == s] for s in ("train", "validation", "test"))
    trva, lab = pd.concat([tr, va]), pd.concat([tr, va, te])

    val_m = metrics(va, lgbm(params).fit(X(tr), y(tr)).predict(X(va)))
    test_m = metrics(te, lgbm(params).fit(X(trva), y(trva)).predict(X(te)))

    lo_a, hi_a = (1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2
    qfit = lambda d: (lgbm(params, "quantile", lo_a).fit(X(d), y(d)), lgbm(params, "quantile", hi_a).fit(X(d), y(d)))

    def qpred(ms, d):
        a, b = ms[0].predict(X(d)), ms[1].predict(X(d))
        return np.minimum(a, b), np.maximum(a, b)

    lo, hi = qpred(qfit(tr), va)
    q_val = conformal(lo, hi, y(va))
    lo, hi = qpred(qfit(trva), te)
    inside = (y(te) >= lo - q_val) & (y(te) <= hi + q_val)
    tent = (te.budget_nominal >= TENTPOLE_BUDGET).values
    q_test = conformal(lo, hi, y(te))

    final = lgbm(params).fit(X(lab), y(lab))
    q_lo, q_hi = qfit(lab)
    model = {"features": num + cat, "cats": cats, "q": q_test, "point": export_model(final.booster_),
             "lo": export_model(q_lo.booster_), "hi": export_model(q_hi.booster_)}
    (MODELS / "forecaster_nobudget.json").write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    out = {"features_dropped": DROP, "lightgbm_params": params, "validation": val_m, "test": test_m,
           "interval_test_coverage_pct": float(inside.mean() * 100),
           "interval_test_coverage_tentpole_pct": float(inside[tent].mean() * 100), "conformal_q_test": q_test,
           "main_model_test": res["results"]["LightGBM"]["test"]}
    (MODELS / "results_nobudget.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, m in (("no-budget", test_m), ("main", res["results"]["LightGBM"]["test"])):
        print(f"{name:10s} test MdAPE {m['all']['median_ape_pct']:.1f}%  tentpole MdAPE "
              f"{m['tentpole']['median_ape_pct']:.1f}%  tentpole MAE ${m['tentpole']['mae_usd'] / 1e6:.1f}M")
    print(f"80% interval coverage on test: {inside.mean():.1%} (tentpoles {inside[tent].mean():.1%})")


if __name__ == "__main__":
    main()
