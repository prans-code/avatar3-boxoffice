"""Build models/lookups.json: the film history the forecaster needs for new films.

    python -I src/lookups.py        (after build.py; needs the TMDB cache from fetch.py)

Contents, all derived from data/processed/films.csv and the cached TMDB credits:
  cpi     annual factor to 2025 dollars, by year
  films   TMDB id -> log US opening in 2025 dollars (for "previous instalment")
  people  TMDB person id -> [[release date, log opening], ...] for each film where they
          were one of the first two directors or top three cast (for track records)

Box-office figures are published here only in rounded form (log values to 2 decimal
places, about +/-0.5%), in line with the dashboard; the full figures stay private.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
from build import cpi_factors, load_tmdb
from common import MODELS, PROCESSED

DP = 2  # decimal places for log openings


def main():
    df = pd.read_csv(PROCESSED / "films.csv", parse_dates=["release_date"])
    films, people, missing = {}, {}, 0
    for r in df.itertuples():
        y = round(float(r.log_opening_real), DP)
        films[int(r.tmdb_id)] = y
        m = load_tmdb(int(r.tmdb_id))
        if m is None:
            missing += 1
            continue
        cred = m.get("credits", {})
        dirs = [c["id"] for c in cred.get("crew", []) if c.get("job") == "Director"][:2]
        cast = [c["id"] for c in sorted(cred.get("cast", []), key=lambda c: c.get("order", 99))[:3]]
        for p in set(dirs) | set(cast):
            people.setdefault(int(p), []).append([str(r.release_date.date()), y])
    cpi = {int(k): round(float(v), 6) for k, v in cpi_factors().items()}
    out = {
        "note": ("Derived from Box Office Mojo figures (via a public archive dataset) and TMDB credits. "
                 "Log US opening weekend in 2025 dollars, rounded to 2 decimal places."),
        "cpi": cpi, "films": films, "people": {k: sorted(v) for k, v in people.items()},
    }
    path = MODELS / "lookups.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"lookups.json: {len(films)} films, {len(people)} people, {missing} films without a TMDB record, "
          f"{path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
