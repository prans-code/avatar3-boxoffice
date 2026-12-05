"""Step 4: compare the frozen forecast with the actual opening, draw charts, feed the dashboard.

    python -I src/evaluate.py

This is the only script that knows the hold-out film's actual opening, and it runs
after every model has been trained and saved.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CHARTS, DASHBOARD, HOLDOUT_ACTUAL_OPENING, HOLDOUT_ACTUAL_SOURCE, MODELS,
                    PROCESSED, TENTPOLE_BUDGET)

BLUE, ORANGE, AQUA, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5b4ae", "axes.titleweight": "bold", "axes.titlesize": 11,
                     "figure.dpi": 130, "savefig.bbox": "tight", "text.parse_math": False})

LABELS = {
    "log_budget_real": "Budget (2025 $)", "budget_known": "Budget known",
    "runtime": "Runtime", "month": "Release month", "weekday": "Release weekday",
    "holiday_window": "Holiday window", "summer": "Summer release",
    "original_language_en": "English-language", "in_collection": "In a franchise",
    "is_sequel": "Is a sequel", "sequel_number": "Instalment number",
    "prev_log_opening_real": "Previous instalment's opening",
    "days_since_prev": "Days since previous instalment",
    "director_prior_log_opening": "Director's prior openings",
    "director_prior_films": "Director's prior film count",
    "cast_prior_log_opening_mean": "Top cast prior openings (mean)",
    "cast_prior_log_opening_max": "Top cast prior openings (best)",
    "cast_prior_films": "Top cast prior film count", "rating": "MPAA rating", "studio": "Studio",
}


def label(f):
    if f.startswith("genre_"):
        return "Genre: " + f[6:].replace("_", " ").title()
    return LABELS.get(f, f)


def m(x):
    return round(x / 1e6, 1)


def main():
    res = json.loads((MODELS / "results.json").read_text(encoding="utf-8"))
    tp = pd.read_csv(MODELS / "test_predictions.csv", parse_dates=["release_date"])
    films = pd.read_csv(PROCESSED / "films.csv", parse_dates=["release_date"])
    imp = pd.read_csv(MODELS / "shap_importance.csv")
    shh = pd.read_csv(MODELS / "shap_holdout.csv")
    flog = pd.read_csv(PROCESSED / "filter_log.csv")
    hold = res["holdout"]
    chosen = res["chosen_model"]
    actual = HOLDOUT_ACTUAL_OPENING
    pred = hold["predictions"][chosen]
    lo, hi = hold["interval_80"]

    # ----- summary -----
    comparison = {name: {"prediction_musd": m(p), "error_musd": m(p - actual),
                         "error_pct": round((p - actual) / actual * 100, 1)}
                  for name, p in hold["predictions"].items()}
    summary = {"actual_musd": m(actual), "actual_source": HOLDOUT_ACTUAL_SOURCE, "chosen_model": chosen,
               "prediction_musd": m(pred), "interval_80_musd": [m(lo), m(hi)],
               "actual_inside_interval": bool(lo <= actual <= hi), "by_model": comparison}
    (MODELS / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # ----- chart 1: model comparison on the test set -----
    names = list(res["results"])
    allv = [res["results"][n]["test"]["all"]["median_ape_pct"] for n in names]
    tenv = [res["results"][n]["test"]["tentpole"]["median_ape_pct"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    b1 = ax.bar(x - 0.2, allv, 0.38, color=BLUE, label="All test films")
    b2 = ax.bar(x + 0.2, tenv, 0.38, color=ORANGE, label=f"Tentpoles (budget ≥ $150M)")
    ax.bar_label(b1, fmt="%.0f%%", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.0f%%", fontsize=8, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Median absolute % error")
    ax.set_title("Test set (2022–2024): lower is better")
    ax.legend(frameon=False)
    fig.savefig(CHARTS / "model_comparison.png")
    plt.close(fig)

    # ----- chart 2: predicted vs actual on the test set, hold-out highlighted -----
    tent = tp.budget_nominal >= TENTPOLE_BUDGET
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(tp.loc[~tent, chosen] / 1e6, tp.loc[~tent, "opening_domestic"] / 1e6, s=10,
               color=BLUE, alpha=0.45, label="Test film")
    ax.scatter(tp.loc[tent, chosen] / 1e6, tp.loc[tent, "opening_domestic"] / 1e6, s=28,
               color=AQUA, edgecolor="white", linewidth=0.6, label="Test tentpole (budget ≥ $150M)")
    ax.errorbar([pred / 1e6], [actual / 1e6], xerr=[[pred / 1e6 - lo / 1e6], [hi / 1e6 - pred / 1e6]],
                fmt="o", ms=10, color=ORANGE, mec="white", mew=1.2, capsize=4,
                label="Avatar: Fire and Ash (80% interval)")
    lim = [0.01, 500]
    ax.plot(lim, lim, color=GREY, lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted opening ($M, log scale)",
           ylabel="Actual opening ($M, log scale)", title=f"{chosen}: predicted vs actual")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(CHARTS / "predicted_vs_actual.png")
    plt.close(fig)

    # ----- chart 3: global feature importance (mean |SHAP|) -----
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([label(f) for f in top.feature], top.mean_abs_shap, color=BLUE, height=0.6)
    ax.set(xlabel="Mean |SHAP value| (log opening)", title="What drives the LightGBM forecast")
    fig.savefig(CHARTS / "feature_importance.png")
    plt.close(fig)

    # ----- chart 4: hold-out drivers -----
    t = shh.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([f"{label(f)} = {fmt_value(f, v)}" for f, v in zip(t.feature, t.value)], t.shap,
            color=[ORANGE if s > 0 else BLUE for s in t.shap], height=0.6)
    ax.axvline(0, color=GREY, lw=1)
    ax.set(xlabel="SHAP contribution (log opening; +0.1 ≈ +10.5%)",
           title="Avatar: Fire and Ash: what pushed the forecast up or down")
    fig.savefig(CHARTS / "holdout_drivers.png")
    plt.close(fig)

    # ----- chart 5: the franchise -----
    av = films[films.tmdb_id.isin([19995, 76600])].sort_values("release_date")
    fr = [{"title": r.title, "year": int(r.release_date.year), "nominal_musd": m(r.opening_domestic),
           "real_2025_musd": m(r.opening_real)} for r in av.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = [f"{f['title']}\n({f['year']})" for f in fr] + ["Avatar: Fire and Ash\n(2025)"]
    ax.bar(xs[:-1], [f["real_2025_musd"] for f in fr], color=GREY, width=0.55, label="Actual, 2025 dollars")
    ax.bar(xs[-1], actual / 1e6, color=AQUA, width=0.55, label="Actual")
    ax.errorbar([xs[-1]], [pred / 1e6], yerr=[[pred / 1e6 - lo / 1e6], [hi / 1e6 - pred / 1e6]], fmt="D",
                color=ORANGE, ms=8, capsize=5, label=f"Forecast ({chosen}, 80% interval)")
    for i, f in enumerate(fr):
        ax.text(i, f["real_2025_musd"] + 4, f"${f['real_2025_musd']:.0f}M", ha="center", fontsize=8)
    ax.text(2.3, actual / 1e6, f"${actual/1e6:.0f}M", va="center", fontsize=8)
    ax.set(ylabel="US opening weekend ($M)", title="Avatar films: US opening weekends")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(CHARTS / "avatar_franchise.png")
    plt.close(fig)

    # ----- dashboard data (film explorer, error analysis, exported model) -----
    import dashboard
    dashboard.main()
    print("Charts written to charts/; dashboard data embedded in dashboard/index.html")


def fmt_value(f, v):
    try:
        x = float(v)
    except ValueError:
        return v
    if np.isnan(x):
        return "n/a"
    if f in ("log_budget_real", "prev_log_opening_real", "director_prior_log_opening",
             "cast_prior_log_opening_mean", "cast_prior_log_opening_max"):
        return f"${np.exp(x)/1e6:.0f}M"
    return f"{x:.0f}"


if __name__ == "__main__":
    main()
