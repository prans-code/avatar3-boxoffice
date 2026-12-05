"""Step 5: build the dashboard data and embed it in dashboard/index.html.

    python -I src/dashboard.py      (also run at the end of evaluate.py)

Everything shown on the dashboard comes from the pipeline:
  * film explorer: out-of-sample predictions for every validation film (models fitted
    on train) and test film (models refitted on train + validation), with their 80%
    intervals and per-film SHAP drivers;
  * error analysis and interval calibration are computed in the page from those rows;
  * feature importance and dependence use SHAP values of the final LightGBM model;
  * the what-if tool runs the exported final LightGBM trees (point forecast and the two
    quantile models behind the 80% interval) in the browser.

The models are refitted with the saved settings from models/results.json. LightGBM is
deterministic here, so the refits reproduce models/test_predictions.csv and the saved
final model; the script stops if they do not.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from common import (DASHBOARD, HOLDOUT_ACTUAL_OPENING, HOLDOUT_ACTUAL_SOURCE, MODELS, PROCESSED,
                    TENTPOLE_BUDGET)
from evaluate import fmt_value, label
from train import COVERAGE, BudgetMedian, feature_lists, lgb_frame, lgbm, load, ridge

AVATAR_IDS = [19995, 76600]  # Avatar (2009), Avatar: The Way of Water (2022)

# The pre-release forecasts in archive/01_build_dataset_from_split.ipynb and
# archive/02_train_models_from_split.ipynb, uploaded to GitHub on 16 December 2025 (US$ millions).
ORIGINAL_FORECASTS = {
    "date": "2025-12-16",
    "forecasts": [
        {"key": "written", "label": "Written summary", "note": "the figure stated in the notebook's text", "v": 139.0},
        {"key": "code", "label": "Main model output", "note": "XGBoost, printed by the code", "v": 269.28},
        {"key": "scenarios", "label": "Bear, base, bull", "note": "budget scenarios, base case marked", "v": 258.22, "lo": 254.6, "hi": 258.22},
        {"key": "stacked", "label": "Stacked model", "note": "second notebook; broken", "v": 16.11},
    ],
}


def sig3(x):
    """Per-film box-office figures are shown rounded (3 significant figures), not as the source's exact values."""
    return float(f"{x:.3g}")
SAMPLE_PER_FEATURE = 700
TOP_DRIVERS = 6

EXPLAIN = {
    "log_budget_real": "Production budget in 2025 dollars. Bigger budgets usually mean wider releases and more marketing, so this is the strongest single signal.",
    "budget_known": "Whether TMDB lists a budget. Films without one tend to be smaller releases.",
    "runtime": "Running time in minutes. Long films are often event films, but they also get fewer screenings per day.",
    "month": "Calendar month of the US release. Summer and holiday months behave differently.",
    "weekday": "Day of the week the film opened (most open on a Friday; holiday releases sometimes on a Wednesday).",
    "holiday_window": "Opening weekend overlaps Memorial Day, 4 July, Thanksgiving or the Christmas fortnight.",
    "summer": "Released between May and August.",
    "original_language_en": "Original language is English.",
    "in_collection": "Part of a franchise (a TMDB collection).",
    "is_sequel": "Not the first film in its franchise.",
    "sequel_number": "Which instalment of the franchise this is (1 for the first).",
    "prev_log_opening_real": "US opening of the previous film in the franchise, in 2025 dollars.",
    "days_since_prev": "Days since the previous instalment opened. Long gaps can cool interest.",
    "director_prior_log_opening": "Average opening of the director's earlier films in the data (only films released before this one).",
    "director_prior_films": "How many earlier films by the director are in the data.",
    "cast_prior_log_opening_mean": "Average of the top three cast members' earlier openings.",
    "cast_prior_log_opening_max": "Best earlier opening among the top three cast members.",
    "cast_prior_films": "Total earlier films of the top three cast members in the data.",
    "rating": "US certificate (MPAA). R-rated films cannot reach unaccompanied under-17s.",
    "studio": "Parent studio group, from TMDB production companies. Big studios have wider distribution.",
}
GENRE_EXPLAIN = "Genre flag from TMDB (a film can have several)."
LOG_DOLLAR = {"log_budget_real", "prev_log_opening_real", "director_prior_log_opening",
              "cast_prior_log_opening_mean", "cast_prior_log_opening_max"}


def musd(x):
    return round(float(x) / 1e6, 3)


def tier(b):
    if not np.isfinite(b) or b <= 0:
        return "Unknown"
    for cut, name in [(20e6, "Under $20M"), (50e6, "$20M to $50M"), (100e6, "$50M to $100M"),
                      (TENTPOLE_BUDGET, "$100M to $150M")]:
        if b < cut:
            return name
    return "$150M or more"


def export_tree(t):
    """Flatten one LightGBM tree (from dump_model) into compact arrays.

    Node row: [feature, threshold or category list, flags, left, right]; a child < 0 is
    leaf ~child. flags bit 0 = categorical, bit 1 = default left, bits 2-3 = missing type
    (0 none, 1 zero, 2 NaN).
    """
    nodes, leaves = [], []

    def walk(n):
        if "leaf_value" in n:
            leaves.append(round(n["leaf_value"], 6))
            return ~(len(leaves) - 1)
        i = len(nodes)
        nodes.append(None)
        cat = n["decision_type"] == "=="
        thr = [int(c) for c in str(n["threshold"]).split("||")] if cat else float(f"{n['threshold']:.10g}")
        flags = int(cat) | (int(n["default_left"]) << 1) | ({"None": 0, "Zero": 1, "NaN": 2}[n["missing_type"]] << 2)
        left, right = walk(n["left_child"]), walk(n["right_child"])
        nodes[i] = [n["split_feature"], thr, flags, left, right]
        return i

    walk(t["tree_structure"])
    return {"n": nodes, "v": leaves}


def export_model(booster):
    d = booster.dump_model()
    return [export_tree(t) for t in d["tree_info"]]


def conformal(lo, hi, yy):
    s = np.maximum(lo - yy, yy - hi)
    k = int(np.ceil((len(yy) + 1) * COVERAGE)) - 1
    return float(np.sort(s)[min(k, len(s) - 1)])


def main():
    res = json.loads((MODELS / "results.json").read_text(encoding="utf-8"))
    tp = pd.read_csv(MODELS / "test_predictions.csv")
    imp = pd.read_csv(MODELS / "shap_importance.csv")
    shh = pd.read_csv(MODELS / "shap_holdout.csv")
    flog = pd.read_csv(PROCESSED / "filter_log.csv")
    df, hold = load()
    num, cat = feature_lists(df)
    feats = num + cat
    cats = {c: sorted(df[c].dropna().unique()) for c in cat}
    params = res["lightgbm_params"]
    y = lambda d: d.log_opening_real.values
    tr, va, te = (df[df.split == s] for s in ("train", "validation", "test"))
    trva, lab = pd.concat([tr, va]), pd.concat([tr, va, te])
    X = lambda d: lgb_frame(d, num, cat, cats)
    lo_a, hi_a = (1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2

    def qfit(d):
        return (lgbm(params, "quantile", lo_a).fit(X(d), y(d)), lgbm(params, "quantile", hi_a).fit(X(d), y(d)))

    def qpred(ms, d):
        a, b = ms[0].predict(X(d)), ms[1].predict(X(d))
        return np.minimum(a, b), np.maximum(a, b)

    # ----- out-of-sample predictions: validation (fit on train), test (fit on train + validation) -----
    lgb_tr, lgb_trva = lgbm(params).fit(X(tr), y(tr)), lgbm(params).fit(X(trva), y(trva))
    p_te = np.exp(lgb_trva.predict(X(te))) / te.cpi_factor.values
    if not np.allclose(p_te, tp["LightGBM"].values, rtol=1e-6):
        raise SystemExit("Refitted LightGBM does not reproduce models/test_predictions.csv; run train.py first.")
    lo_v, hi_v = qpred(qfit(tr), va)
    q_val = conformal(lo_v, hi_v, y(va))
    val = va[["tmdb_id"]].copy()
    val["LightGBM"] = np.exp(lgb_tr.predict(X(va))) / va.cpi_factor.values
    val["Ridge regression"] = np.exp(ridge(res["ridge_alpha"], num, cat).fit(tr, y(tr)).predict(va)) / va.cpi_factor.values
    val["Median by budget decile"] = np.exp(BudgetMedian().fit(tr, y(tr)).predict(va)) / va.cpi_factor.values
    val["pi_low"] = np.exp(lo_v - q_val) / va.cpi_factor.values
    val["pi_high"] = np.exp(hi_v + q_val) / va.cpi_factor.values

    # ----- per-film SHAP from the model that made each prediction -----
    def drivers(model, d):
        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(X(d))
        base = float(np.ravel(ex.expected_value)[0])
        out = []
        for i in range(len(d)):
            order = np.argsort(-np.abs(sv[i]))[:TOP_DRIVERS]
            row = d.iloc[i]
            top = [[label(feats[j]) + " = " + fmt_value(feats[j], row[feats[j]]), round(float(sv[i, j]), 4)] for j in order]
            out.append((top, round(float(sv[i].sum() - sv[i, order].sum()), 4)))
        return base, out

    base_v, drv_v = drivers(lgb_tr, va)
    base_t, drv_t = drivers(lgb_trva, te)

    genres = [c for c in df.columns if c.startswith("genre_")]
    films = []
    for split, d, preds, drv, base in (("v", va, val.set_index("tmdb_id"), drv_v, base_v),
                                       ("t", te, tp.set_index("tmdb_id"), drv_t, base_t)):
        for i, r in enumerate(d.itertuples()):
            p = preds.loc[r.tmdb_id]
            b = r.budget_nominal if r.budget_known == 1 else np.nan
            films.append({
                "id": int(r.tmdb_id), "t": r.title, "d": str(r.release_date.date()), "s": split,
                "a": musd(r.opening_domestic), "p": musd(p["LightGBM"]), "r": musd(p["Ridge regression"]),
                "b": musd(p["Median by budget decile"]), "lo": musd(p["pi_low"]), "hi": musd(p["pi_high"]),
                "bud": None if np.isnan(b) else musd(b), "tier": tier(b),
                "g": [g[6:].replace("_", " ").title() for g in genres if getattr(r, g) == 1],
                "m": int(r.month), "st": r.studio, "rt": r.rating, "fr": int(r.in_collection),
                "base": round(base, 4), "sh": drv[i][0], "rest": drv[i][1]})
    lgb_metrics = res["results"]["LightGBM"]["test"]["all"]
    ape = [abs(f["p"] - f["a"]) / f["a"] for f in films if f["s"] == "t"]
    assert abs(np.median(ape) * 100 - lgb_metrics["median_ape_pct"]) < 0.05, "film rows disagree with results.json"
    for f in films:  # round actuals only after the check above, which needs the exact figures
        f["a"] = sig3(f["a"])

    # ----- final model: check against the saved booster, then export it and the quantile models -----
    final = lgb.Booster(model_file=str(MODELS / "lightgbm_final.txt"))
    refit = lgbm(params).fit(X(lab), y(lab))
    if not np.allclose(refit.predict(X(hold)), final.predict(X(hold)), rtol=1e-9):
        raise SystemExit("Refitted final LightGBM differs from models/lightgbm_final.txt; run train.py first.")
    q_lo, q_hi = qfit(lab)
    q_test = res["conformal_q_test"]
    hrow = hold.iloc[0]
    model = {
        "features": feats, "cats": cats, "q": q_test,
        "point": export_model(final), "lo": export_model(q_lo.booster_), "hi": export_model(q_hi.booster_),
        "holdout": {f: (None if pd.isna(hrow[f]) else (hrow[f] if f in cat else float(hrow[f]))) for f in feats},
        "prev_date": str((hrow.release_date - pd.Timedelta(days=int(hrow.days_since_prev))).date()),
        # check vectors: the pipeline's own what-if grid (final LightGBM) for the browser to reproduce
        "check": res["whatif"],
    }

    # ----- global importance and dependence (final model SHAP on every labelled film) -----
    ex = shap.TreeExplainer(final)
    sv = ex.shap_values(X(lab))
    rng = np.random.default_rng(0)
    top_feats = list(imp.feature.head(15))
    dep = {}
    for f in top_feats:
        j = feats.index(f)
        vals = lab[f].values
        if f in cat or set(pd.unique(lab[f].dropna())) <= {0, 1}:
            g = pd.DataFrame({"v": lab[f].astype(str).values, "s": sv[:, j]}).groupby("v")["s"]
            dep[f] = {"kind": "group", "rows": [[k, round(float(m), 4), int(n)] for k, m, n in
                                                zip(g.mean().index, g.mean().values, g.size().values)]}
        else:
            ok = np.where(~pd.isna(vals))[0]
            pick = rng.choice(ok, size=min(SAMPLE_PER_FEATURE, len(ok)), replace=False)
            xs = np.exp(vals[pick].astype(float)) / 1e6 if f in LOG_DOLLAR else vals[pick].astype(float)
            dep[f] = {"kind": "scatter", "log": f in LOG_DOLLAR, "n_missing": int(pd.isna(vals).sum()),
                      "pts": [[round(float(a), 3), round(float(s), 3)] for a, s in zip(xs, sv[pick, j])]}
        hv = hrow[f]
        dep[f]["avatar"] = (None if pd.isna(hv) else (str(int(hv)) if dep[f]["kind"] == "group" and f not in cat
                            else (hv if f in cat else (float(np.exp(hv) / 1e6) if f in LOG_DOLLAR else float(hv)))))
    importance = [{"key": f, "f": label(f), "v": round(float(v), 4),
                   "x": EXPLAIN.get(f, GENRE_EXPLAIN if f.startswith("genre_") else "")}
                  for f, v in zip(imp.feature, imp.mean_abs_shap)]

    # ----- franchise -----
    av = df[df.tmdb_id.isin(AVATAR_IDS)].sort_values("release_date")
    tpi = tp.set_index("tmdb_id")
    franchise = []
    for r in av.itertuples():
        row = {"title": r.title, "date": str(r.release_date.date()), "split": r.split,
               "budget": musd(r.budget_nominal), "cpi": float(r.cpi_factor),
               "opening": musd(r.opening_domestic), "total": musd(r.total_domestic)}
        if r.tmdb_id in tpi.index:
            row.update(pred=musd(tpi.loc[r.tmdb_id, "LightGBM"]), lo=musd(tpi.loc[r.tmdb_id, "pi_low"]),
                       hi=musd(tpi.loc[r.tmdb_id, "pi_high"]))
        franchise.append(row)
    hold_res = res["holdout"]
    lo, hi = hold_res["interval_80"]
    pred = hold_res["predictions"][res["chosen_model"]]
    franchise.append({"title": hold_res["title"], "date": hold_res["release_date"], "split": "holdout",
                      "budget": musd(hold_res["budget_nominal"]), "cpi": 1.0, "opening": musd(HOLDOUT_ACTUAL_OPENING),
                      "total": None, "pred": musd(pred), "lo": musd(lo), "hi": musd(hi)})

    data = {
        "headline": {"title": hold_res["title"], "release_date": hold_res["release_date"], "model": res["chosen_model"],
                     "prediction": musd(pred), "low": musd(lo), "high": musd(hi), "actual": musd(HOLDOUT_ACTUAL_OPENING),
                     "budget": musd(hold_res["budget_nominal"]), "source": HOLDOUT_ACTUAL_SOURCE,
                     "by_model": {k: musd(v) for k, v in hold_res["predictions"].items()}},
        "results": res["results"], "interval_eval": res["interval_eval"], "splits": res["split_counts"],
        "q_val": q_val, "films": films, "importance": importance, "dependence": dep,
        "drivers": [{"key": f, "f": f"{label(f)} = {fmt_value(f, v)}", "v": round(float(s), 4)}
                    for f, v, s in zip(shh.feature, shh.value, shh.shap)],
        "holdout_base": round(float(np.ravel(ex.expected_value)[0]), 4),
        "franchise": franchise, "filters": flog.to_dict("records"), "model": model,
        "original": ORIGINAL_FORECASTS,
    }
    # the same trees, on their own, for the weekly robot (src/forecaster.py)
    (MODELS / "forecaster.json").write_text(json.dumps(
        {k: model[k] for k in ("features", "cats", "q", "point", "lo", "hi")}, separators=(",", ":")),
        encoding="utf-8")
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    path = DASHBOARD / "index.html"
    html = path.read_text(encoding="utf-8")
    html, n = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                      lambda mo: mo.group(1) + blob + mo.group(2), html, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("Data placeholder not found in dashboard/index.html")
    path.write_text(html, encoding="utf-8")
    print(f"Dashboard data embedded ({len(blob)/1e3:.0f} kB): {len(films)} films, "
          f"{sum(len(t['v']) for t in model['point'])} leaves in the final model.")


if __name__ == "__main__":
    main()
