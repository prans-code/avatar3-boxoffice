"""Check that the lightweight forecasters match the pipeline.

    python -I tests/check_forecaster.py      (needs the local TMDB cache, pandas and Node.js)

1. Trees: src/forecaster.py's tree walker gives the same forecasts as the pipeline's
   saved final LightGBM model (models/lightgbm_final.txt, kept locally) on the
   pipeline's own features. The hold-out film must come out at the published figure.
2. Features: features built from TMDB records by src/forecaster.py, against the
   pipeline's features (data/processed/films.csv) for the 2022-2024 test films. Small
   gaps are expected: the lookups are rounded and TMDB records change over time.
3. Browser: dashboard/forecaster.js (run in Node) gives the same features, model choice
   and forecasts as src/forecaster.py for the same films (main and no-budget models).
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build import load_collection, load_tmdb  # noqa: E402
from forecaster import Forecaster  # noqa: E402

if not (ROOT / "data/processed/films.csv").exists():
    sys.exit("data/processed/films.csv is missing. This check needs the pipeline data: "
             "run steps 1 to 6 in the README (src/fetch.py, build.py, train.py, evaluate.py) first.")

fc = Forecaster()
FEATS = fc.model["features"]
films = pd.read_csv(ROOT / "data/processed/films.csv", parse_dates=["release_date"])
hold = pd.read_csv(ROOT / "data/processed/holdout.csv", parse_dates=["release_date"])
ok = True


def row_feats(r):
    return {k: (None if pd.isna(r[k]) else (r[k] if k in fc.model["cats"] else float(r[k]))) for k in FEATS}


# 1. trees
res = json.loads((ROOT / "models/results.json").read_text(encoding="utf-8"))
h = fc.predict(row_feats(hold.iloc[0]), "main")
want = res["holdout"]["predictions"][res["chosen_model"]] / 1e6
print(f"1. Hold-out forecast {h['forecast']:.3f} against published {want:.3f} (US$M)")
ok &= abs(h["forecast"] - want) < 0.05
final = ROOT / "models/lightgbm_final.txt"
if final.exists():
    import lightgbm as lgb
    from train import CAT, feature_lists, lgb_frame
    num, cat = feature_lists(films)
    cats = {c: sorted(films[c].dropna().unique()) for c in cat}
    b = lgb.Booster(model_file=str(final))
    sample = films.sample(400, random_state=0)
    lg = b.predict(lgb_frame(sample, num, cat, cats))
    py = [math.log(fc.predict(row_feats(r), "main")["forecast"] * 1e6) for _, r in sample.iterrows()]
    gap = max(abs(a - c) for a, c in zip(lg, py))
    print(f"   Tree walker against LightGBM on 400 films: largest gap {gap:.2e} (log scale)")
    ok &= gap < 1e-4  # split thresholds are exported to 10 significant figures
else:
    print("   models/lightgbm_final.txt not found: LightGBM comparison skipped")

# 2. features from TMDB records
test = films[films.release_date >= "2022-01-01"]
recs, diffs, pgap = [], {k: 0 for k in FEATS}, []
for _, r in test.iterrows():
    m = load_tmdb(int(r.tmdb_id))
    c = load_collection(m["belongs_to_collection"]["id"]) if m.get("belongs_to_collection") else None
    f, _ = fc.features(m, c)
    recs.append({"film": m, "collection": c})
    want_f = row_feats(r)
    for k in FEATS:
        a, b2 = f[k], want_f[k]
        same = (a is None and b2 is None) or (a is not None and b2 is not None and
                                                (a == b2 if isinstance(a, str) else abs(a - b2) < 0.011))
        diffs[k] += not same
    pgap.append(abs(math.log(fc.predict(f)["forecast"] / fc.predict(want_f)["forecast"])))
n = len(test)
print(f"2. Features rebuilt from TMDB for {n} test films (2022-2024):")
for k, v in diffs.items():
    if v:
        print(f"   {k}: differs for {v} films ({v / n:.1%})")
pgap.sort()
print(f"   Forecast gap: median {math.expm1(pgap[n // 2]):.2%}, 90th percentile {math.expm1(pgap[int(n * .9)]):.2%}")
ok &= pgap[n // 2] < 0.02

# 3. the browser copy, in Node
with tempfile.TemporaryDirectory() as tmp:
    inp = Path(tmp) / "films.json"
    inp.write_text(json.dumps(recs), encoding="utf-8")
    js = f"""
const fs = require('fs');
const {{ Forecaster }} = require({json.dumps(str(ROOT / 'dashboard/forecaster.js'))});
const fc = new Forecaster(JSON.parse(fs.readFileSync({json.dumps(str(ROOT / 'models/forecaster.json'))})),
                          JSON.parse(fs.readFileSync({json.dumps(str(ROOT / 'models/lookups.json'))})),
                          JSON.parse(fs.readFileSync({json.dumps(str(ROOT / 'models/forecaster_nobudget.json'))})));
const recs = JSON.parse(fs.readFileSync({json.dumps(str(inp))}));
process.stdout.write(JSON.stringify(recs.map((r) => {{ const [f] = fc.features(r.film, r.collection); return [f, fc.predict(f)]; }})));
"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
worst_f, worst_p = 0, 0.0
for rec, (fj, pj) in zip(recs, out):
    fp, _ = fc.features(rec["film"], rec["collection"])
    pp = fc.predict(fp)
    for k in FEATS:
        a, b2 = fp[k], fj.get(k)
        if (a is None) != (b2 is None) or (a is not None and (a != b2 if isinstance(a, str) else abs(a - b2) > 1e-9)):
            worst_f += 1
    worst_p = max(worst_p, abs(pp["forecast"] - pj["forecast"]), abs(pp["low"] - pj["low"]), abs(pp["high"] - pj["high"]))
    worst_f += pp["model"] != pj["model"]
print(f"3. Browser against Python on {len(recs)} films: {worst_f} feature differences, largest forecast gap US${worst_p:.2e}M")
ok &= worst_f == 0 and worst_p < 1e-6

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
