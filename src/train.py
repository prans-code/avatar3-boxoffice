"""Step 3: time-ordered split, tune on validation, score on test, forecast the hold-out.

    python -I src/train.py

Split by US release date:
  train       before 1 January 2017
  validation  1 January 2017 to 29 February 2020
  test        1 January 2022 onwards (2020-03 to 2021-12 was removed in build.py)

Target is log(opening in constant 2025 US dollars). Hyperparameters are chosen on
validation only. The test set is scored once, by models refitted on train +
validation. The hold-out forecast uses models refitted on every labelled film.
This script never reads the hold-out film's box office.
"""
import itertools
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common import MODELS, PROCESSED, TENTPOLE_BUDGET

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
VAL_START, VAL_END, TEST_START = "2017-01-01", "2020-02-29", "2022-01-01"
COVERAGE = 0.80  # prediction interval level

CAT = ["rating", "studio"]
LOG1P = ["sequel_number", "days_since_prev", "director_prior_films", "cast_prior_films"]


def feature_lists(df):
    genres = [c for c in df.columns if c.startswith("genre_")]
    num = ["log_budget_real", "budget_known", "runtime", "month", "weekday", "holiday_window",
           "summer", "original_language_en", "in_collection", "is_sequel", "sequel_number",
           "prev_log_opening_real", "days_since_prev", "director_prior_log_opening",
           "director_prior_films", "cast_prior_log_opening_mean", "cast_prior_log_opening_max",
           "cast_prior_films"] + genres
    return num, CAT


def load():
    df = pd.read_csv(PROCESSED / "films.csv", parse_dates=["release_date"])
    hold = pd.read_csv(PROCESSED / "holdout.csv", parse_dates=["release_date"])
    d = df.release_date
    df["split"] = np.where(d < VAL_START, "train",
                  np.where(d <= VAL_END, "validation", np.where(d >= TEST_START, "test", "unused")))
    return df, hold


# ---------- metrics (reported in nominal US dollars of the release year) ----------
def metrics(df, pred_log):
    actual = df.opening_domestic.values
    pred = np.exp(pred_log) / df.cpi_factor.values
    ape = np.abs(pred - actual) / actual

    def block(mask):
        if mask.sum() == 0:
            return None
        return {"n": int(mask.sum()),
                "mae_usd": float(np.mean(np.abs(pred - actual)[mask])),
                "median_ape_pct": float(np.median(ape[mask]) * 100),
                "log_mae": float(np.mean(np.abs(pred_log - df.log_opening_real.values)[mask])),
                "within_25pct": float(np.mean(ape[mask] <= 0.25) * 100)}

    tent = (df.budget_nominal >= TENTPOLE_BUDGET).values
    return {"all": block(np.ones(len(df), bool)), "tentpole": block(tent)}


# ---------- models ----------
class BudgetMedian:
    """Baseline: median log opening within training budget deciles (plus an 'unknown' bin)."""
    def fit(self, X, y):
        b = X.log_budget_real
        self.edges = np.unique(np.nanquantile(b, np.linspace(0, 1, 11)))
        bins = self._bin(b)
        self.med = pd.Series(y).groupby(bins).median().to_dict()
        self.overall = float(np.median(y))
        return self

    def _bin(self, b):
        idx = np.clip(np.searchsorted(self.edges, b, side="right") - 1, 0, len(self.edges) - 2)
        return np.where(np.isnan(b), -1, idx)

    def predict(self, X):
        return np.array([self.med.get(k, self.overall) for k in self._bin(X.log_budget_real.values)])


def ridge(alpha, num, cat):
    onehot_num = ["month", "weekday"]
    plain = [c for c in num if c not in onehot_num + LOG1P]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), plain),
        ("log", make_pipeline(FunctionTransformer(np.log1p), SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), LOG1P),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat + onehot_num),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


def lgb_frame(X, num, cat, cats=None):
    X = X[num + cat].copy()
    for c in cat:
        X[c] = pd.Categorical(X[c], categories=cats[c] if cats else sorted(X[c].dropna().unique()))
    return X


def lgbm(params, objective="regression", alpha=None):
    p = dict(params, objective=objective, random_state=SEED, verbose=-1, subsample_freq=1,
             deterministic=True, force_row_wise=True, n_jobs=1)
    if alpha is not None:
        p["alpha"] = alpha
    return lgb.LGBMRegressor(**p)


def main():
    df, hold = load()
    num, cat = feature_lists(df)
    cats = {c: sorted(df[c].dropna().unique()) for c in cat}
    tr, va, te = (df[df.split == s] for s in ("train", "validation", "test"))
    split_counts = {s: int((df.split == s).sum()) for s in ("train", "validation", "test", "unused")}
    print("Split sizes:", split_counts)
    y = lambda d: d.log_opening_real.values

    # ----- tune on validation -----
    alphas = np.logspace(-4, 3, 29)
    ridge_scores = [(np.mean(np.abs(ridge(a, num, cat).fit(tr, y(tr)).predict(va) - y(va))), a) for a in alphas]
    best_alpha = min(ridge_scores)[1]

    grid = {"num_leaves": [7, 15, 31, 63], "learning_rate": [0.03, 0.06], "n_estimators": [150, 300, 600, 1000],
            "min_child_samples": [10, 20, 40], "reg_lambda": [0.0, 1.0]}
    fixed = {"subsample": 0.8, "colsample_bytree": 0.8}
    Xtr, Xva = lgb_frame(tr, num, cat, cats), lgb_frame(va, num, cat, cats)
    lgb_scores = []
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals), **fixed)
        pred = lgbm(p).fit(Xtr, y(tr)).predict(Xva)
        lgb_scores.append((np.mean(np.abs(pred - y(va))), json.dumps(p)))
    best_lgb = json.loads(min(lgb_scores)[1])
    print(f"Ridge alpha {best_alpha:.3g}; LightGBM {best_lgb}")

    # ----- validation scores (fit on train), test scores (refit on train + validation) -----
    trva = pd.concat([tr, va])
    Xtrva, Xte = lgb_frame(trva, num, cat, cats), lgb_frame(te, num, cat, cats)
    fitters = {
        "Median by budget decile": (lambda d: BudgetMedian().fit(d, y(d)), lambda m, d: m.predict(d)),
        "Ridge regression": (lambda d: ridge(best_alpha, num, cat).fit(d, y(d)), lambda m, d: m.predict(d)),
        "LightGBM": (lambda d: lgbm(best_lgb).fit(lgb_frame(d, num, cat, cats), y(d)),
                     lambda m, d: m.predict(lgb_frame(d, num, cat, cats))),
    }
    results, test_preds = {}, te[["tmdb_id", "title", "release_date", "opening_domestic",
                                  "budget_nominal", "cpi_factor"]].copy()
    for name, (fit, pred) in fitters.items():
        val_m = metrics(va, pred(fit(tr), va))
        m = fit(trva)
        p = pred(m, te)
        test_preds[name] = np.exp(p) / te.cpi_factor.values
        results[name] = {"validation": val_m, "test": metrics(te, p)}
        print(f"{name:26s} val MdAPE {val_m['all']['median_ape_pct']:.1f}%  "
              f"test MdAPE {results[name]['test']['all']['median_ape_pct']:.1f}%  "
              f"test MAE ${results[name]['test']['all']['mae_usd']/1e6:.2f}M")
    best_model = min(results, key=lambda k: results[k]["validation"]["all"]["log_mae"])
    print("Chosen on validation log MAE:", best_model)

    # ----- prediction interval: conformalised quantile LightGBM -----
    lo_a, hi_a = (1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2

    def qfit(d):
        X = lgb_frame(d, num, cat, cats)
        return (lgbm(best_lgb, "quantile", lo_a).fit(X, y(d)), lgbm(best_lgb, "quantile", hi_a).fit(X, y(d)))

    def qpred(ms, d):
        X = lgb_frame(d, num, cat, cats)
        lo, hi = ms[0].predict(X), ms[1].predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def conformal(lo, hi, yy):
        s = np.maximum(lo - yy, yy - hi)
        k = int(np.ceil((len(yy) + 1) * COVERAGE)) - 1
        return float(np.sort(s)[min(k, len(s) - 1)])

    lo, hi = qpred(qfit(tr), va)
    q_val = conformal(lo, hi, y(va))
    lo, hi = qpred(qfit(trva), te)
    inside = (y(te) >= lo - q_val) & (y(te) <= hi + q_val)
    tent = (te.budget_nominal >= TENTPOLE_BUDGET).values
    interval_eval = {"level_pct": COVERAGE * 100, "test_coverage_pct": float(inside.mean() * 100),
                     "test_coverage_tentpole_pct": float(inside[tent].mean() * 100),
                     "n_tentpole": int(tent.sum())}
    test_preds["pi_low"] = np.exp(lo - q_val) / te.cpi_factor.values
    test_preds["pi_high"] = np.exp(hi + q_val) / te.cpi_factor.values
    q_test = conformal(lo, hi, y(te))  # out-of-sample correction used for the final models
    print(f"80% interval coverage on test: {interval_eval['test_coverage_pct']:.1f}% "
          f"(tentpoles {interval_eval['test_coverage_tentpole_pct']:.1f}%, n={tent.sum()})")

    # ----- final models on every labelled film; forecast the hold-out -----
    lab = pd.concat([tr, va, te])
    final = {name: fit(lab) for name, (fit, _) in fitters.items()}
    hold_pred = {name: float(np.exp(pred(final[name], hold)[0]) / hold.cpi_factor.iloc[0])
                 for name, (_, pred) in fitters.items()}
    qlo, qhi = qpred(qfit(lab), hold)
    interval = [float(np.exp(qlo[0] - q_test) / hold.cpi_factor.iloc[0]),
                float(np.exp(qhi[0] + q_test) / hold.cpi_factor.iloc[0])]
    print("Hold-out forecasts ($M):", {k: round(v / 1e6, 1) for k, v in hold_pred.items()},
          "80% interval", [round(v / 1e6, 1) for v in interval])

    # ----- explain the final LightGBM with SHAP -----
    lgb_final = final["LightGBM"]
    Xlab = lgb_frame(lab, num, cat, cats)
    expl = shap.TreeExplainer(lgb_final)
    sv = expl.shap_values(Xlab)
    imp = pd.Series(np.abs(sv).mean(0), index=Xlab.columns).sort_values(ascending=False)
    Xh = lgb_frame(hold, num, cat, cats)
    sh = pd.DataFrame({"feature": Xh.columns, "value": Xh.iloc[0].astype(str).values,
                       "shap": expl.shap_values(Xh)[0]}).sort_values("shap", key=np.abs, ascending=False)
    imp.rename("mean_abs_shap").to_csv(MODELS / "shap_importance.csv", index_label="feature")
    sh.to_csv(MODELS / "shap_holdout.csv", index=False)

    # ----- what-if grid for the dashboard (final LightGBM, hold-out film's other features fixed) -----
    windows = {"Mid-December (holiday)": "2025-12-19", "Thanksgiving week": "2025-11-26",
               "Early July (holiday)": "2025-07-03", "Memorial Day weekend": "2025-05-23",
               "Mid-March (no holiday)": "2025-03-14", "Early October (no holiday)": "2025-10-03"}
    from build import holiday_window
    budgets = list(range(100, 501, 25))
    whatif = {"budgets_musd": budgets, "windows": {}}
    for wname, wdate in windows.items():
        d = pd.Timestamp(wdate)
        rows = pd.concat([hold] * len(budgets), ignore_index=True)
        rows["month"], rows["weekday"] = d.month, d.weekday()
        rows["holiday_window"], rows["summer"] = holiday_window(d), int(d.month in (5, 6, 7, 8))
        rows["log_budget_real"] = np.log(np.array(budgets) * 1e6 * hold.cpi_factor.iloc[0])
        rows["budget_known"] = 1
        whatif["windows"][wname] = [round(float(v) / 1e6, 1) for v in
                                    np.exp(lgb_final.predict(lgb_frame(rows, num, cat, cats))) / hold.cpi_factor.iloc[0]]

    test_preds.to_csv(MODELS / "test_predictions.csv", index=False)
    lgb_final.booster_.save_model(str(MODELS / "lightgbm_final.txt"))
    out = {"split_counts": split_counts, "split_rule": {"validation": [VAL_START, VAL_END], "test_start": TEST_START},
           "ridge_alpha": float(best_alpha), "lightgbm_params": best_lgb, "chosen_model": best_model,
           "results": results, "interval_eval": interval_eval, "conformal_q_test": q_test,
           "holdout": {"tmdb_id": int(hold.tmdb_id.iloc[0]), "title": hold.title.iloc[0],
                       "release_date": str(hold.release_date.iloc[0].date()),
                       "budget_nominal": float(hold.budget_nominal.iloc[0]),
                       "predictions": hold_pred, "interval_80": interval},
           "whatif": whatif, "features": num + cat}
    (MODELS / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved models/results.json")


if __name__ == "__main__":
    main()
