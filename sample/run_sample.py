"""Run the pipeline on made-up films, with no TMDB key and no download.

    python -I sample/run_sample.py

boxoffice_targets_sample.csv holds 420 invented films with random figures. This script
invents matching film details in TMDB's format, then runs build.py, train.py and
evaluate.py on them. Everything is written to sample/output/ (git-ignored), so the real
results in data/, models/, charts/ and dashboard/ are not touched.

The results mean nothing: they only show that the pipeline runs. Charts and the dashboard
in sample/output/ still carry the real film's name, because evaluate.py is written for it.
"""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "output"
HOLDOUT_ID = 83533  # the id the pipeline treats as its hold-out film
HOLDOUT_SERIES = 900
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Drama", "Horror", "Science Fiction", "Thriller"]


def film(rng, mid, title, released, budget, series):
    """One invented film in the shape of TMDB's movie record."""
    return {
        "id": mid, "title": title, "original_title": title, "imdb_id": None,
        "release_date": released, "budget": budget, "runtime": rng.randint(85, 160),
        "original_language": "en" if rng.random() < 0.9 else "fr",
        "genres": [{"name": g} for g in rng.sample(GENRES, 2)],
        "production_companies": [{"name": f"Made-up Studio {rng.randint(1, 5)}"}],
        "belongs_to_collection": {"id": series} if series else None,
        "release_dates": {"results": [{"iso_3166_1": "US", "release_dates": [
            {"type": 3, "release_date": released + "T00:00:00.000Z",
             "certification": rng.choice(["PG", "PG-13", "R"])}]}]},
        "credits": {"crew": [{"id": rng.randint(1, 60), "job": "Director"}],
                    "cast": [{"id": rng.randint(100, 250), "order": k} for k in range(3)]},
    }


def make_inputs():
    raw = OUT / "data" / "raw"
    tmdb = raw / "tmdb"
    tmdb.mkdir(parents=True)
    shutil.copy(HERE / "boxoffice_targets_sample.csv", OUT / "boxoffice_targets_template.csv")
    (OUT / "dashboard").mkdir()
    shutil.copy(ROOT / "dashboard" / "index.html", OUT / "dashboard" / "index.html")

    rng = random.Random(42)
    series_parts = {}
    films = []
    targets = pd.read_csv(HERE / "boxoffice_targets_sample.csv")
    for i, t in enumerate(targets.itertuples()):
        released = f"{t.release_year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        # Bigger openings get bigger budgets, so the models have a pattern to find; some are unknown (0).
        budget = 0 if rng.random() < 0.1 else int(t.opening_domestic * rng.uniform(1.2, 2.6))
        series = 1 + i % 40 if i % 4 == 0 else None
        films.append(film(rng, int(t.tmdb_id), t.title, released, budget, series))
    films.append(film(rng, HOLDOUT_ID, "Made-up Hold-out Film", "2025-12-19", 200_000_000, HOLDOUT_SERIES))
    series_parts[HOLDOUT_SERIES] = [{"id": films[0]["id"], "release_date": films[0]["release_date"]}]

    for f in films:
        if f["belongs_to_collection"]:
            series_parts.setdefault(f["belongs_to_collection"]["id"], []).append(
                {"id": f["id"], "release_date": f["release_date"]})
        (tmdb / f"movie_{f['id']}.json").write_text(json.dumps(f), encoding="utf-8")
    for cid, parts in series_parts.items():
        (tmdb / f"collection_{cid}.json").write_text(json.dumps({"id": cid, "parts": parts}), encoding="utf-8")

    # An invented price index that rises 2.5% a year.
    cpi = [f"{y}-{m:02d}-01,{150 * 1.025 ** (y - 1995):.3f}" for y in range(1995, 2026) for m in range(1, 13)]
    (raw / "cpi_cpiaucns.csv").write_text("observation_date,CPIAUCNS\n" + "\n".join(cpi) + "\n", encoding="utf-8")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    make_inputs()
    env = {**os.environ, "BOXOFFICE_ROOT": str(OUT)}
    for script in ("build.py", "train.py", "evaluate.py"):
        print(f"\n=== {script} (made-up data) ===", flush=True)
        subprocess.run([sys.executable, "-I", str(ROOT / "src" / script)], env=env, check=True)
    print("\nThe pipeline ran on made-up films. The figures above mean nothing. Output: sample/output/")


if __name__ == "__main__":
    main()
