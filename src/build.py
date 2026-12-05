"""Step 2: clean the targets, join TMDB metadata and build pre-release features.

    python -I src/build.py

Outputs
  data/processed/films.csv       one row per film with features and target
  data/processed/holdout.csv     the hold-out film (features only, no target)
  data/processed/filter_log.csv  every filter with the rows remaining
"""
import json
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
from common import CPI_BASE_YEAR, HOLDOUT_TMDB_ID, PROCESSED, RAW, TARGETS_CSV, TMDB_RAW

PANDEMIC = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"))
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
          "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
          "Science Fiction", "Thriller", "War", "Western"]
RATINGS = ["G", "PG", "PG-13", "R"]
STUDIO_RULES = [  # (parent group, regex on production company name); first match wins
    ("Disney", r"walt disney|disney|pixar|marvel studios|lucasfilm|20th century studios|searchlight"),
    ("Fox", r"twentieth century fox|20th century fox|fox 2000|fox searchlight"),
    ("Warner", r"warner bros|new line|dc films|dc entertainment|legendary"),
    ("Universal", r"universal|illumination|focus features|dreamworks animation"),
    ("Sony", r"columbia pictures|sony pictures|screen gems|tristar|tri-star"),
    ("Paramount", r"paramount|nickelodeon movies"),
    ("Lionsgate", r"lionsgate|lions gate|summit entertainment"),
]

log = []


def step(name, df):
    log.append({"step": name, "rows": len(df)})
    print(f"{len(df):>6}  {name}")
    return df


def load_tmdb(mid):
    f = TMDB_RAW / f"movie_{mid}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text(encoding="utf-8"))
    return None if m.get("_missing") or not m.get("id") else m


def load_collection(cid):
    f = TMDB_RAW / f"collection_{cid}.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text(encoding="utf-8"))
    return None if c.get("_missing") else c


def us_release(m):
    """US theatrical date and certification from release_dates, else the primary date."""
    date, cert = None, None
    for country in m.get("release_dates", {}).get("results", []):
        if country["iso_3166_1"] != "US":
            continue
        rels = sorted(country["release_dates"], key=lambda r: r["release_date"])
        theatrical = [r for r in rels if r["type"] in (2, 3)]  # 2 = limited, 3 = wide
        if theatrical:
            date = theatrical[0]["release_date"][:10]  # earliest US theatrical date
        certs = [r["certification"].strip() for r in rels if r["certification"].strip()]
        cert = certs[0] if certs else None
    if date is None and m.get("release_date"):
        date = m["release_date"]
    return (pd.Timestamp(date) if date else pd.NaT), cert


def norm(t):
    t = str(t).lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def title_match(a, m):
    """Titles agree if they are similar, or one contains the other (subtitles vary by source)."""
    a = norm(a)
    for k in ("title", "original_title"):
        b = norm(m.get(k, ""))
        if not b:
            continue
        short, long_ = sorted((a, b), key=len)
        if SequenceMatcher(None, a, b).ratio() >= 0.6 or (len(short) >= 3 and f" {short} " in f" {long_} "):
            return True
    return False


def studio_group(m):
    for c in m.get("production_companies", []):
        for group, pat in STUDIO_RULES:
            if re.search(pat, c["name"].lower()):
                return group
    return "Other"


def thanksgiving(y):
    nov1 = pd.Timestamp(y, 11, 1)
    return nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)


def memorial_day(y):
    may31 = pd.Timestamp(y, 5, 31)
    return may31 - pd.Timedelta(days=may31.weekday())


def holiday_window(d):
    """Release falls in a US holiday corridor (opening weekend overlaps a holiday)."""
    y = d.year
    windows = [
        (memorial_day(y) - pd.Timedelta(days=6), memorial_day(y)),
        (pd.Timestamp(y, 6, 28), pd.Timestamp(y, 7, 6)),
        (thanksgiving(y) - pd.Timedelta(days=3), thanksgiving(y) + pd.Timedelta(days=3)),
        (pd.Timestamp(y, 12, 15), pd.Timestamp(y, 12, 31)),
    ]
    return int(any(a <= d <= b for a, b in windows))


def cpi_factors():
    cpi = pd.read_csv(RAW / "cpi_cpiaucns.csv")
    cpi.columns = ["date", "cpi"]
    cpi["year"] = pd.to_datetime(cpi["date"]).dt.year
    annual = cpi.groupby("year")["cpi"].agg(["mean", "size"])
    annual = annual[annual["size"] == 12]["mean"]
    if CPI_BASE_YEAR not in annual.index:
        raise SystemExit(f"CPI for {CPI_BASE_YEAR} is incomplete in the cached series.")
    return annual[CPI_BASE_YEAR] / annual  # multiply nominal USD by this


def main():
    t = pd.read_csv(TARGETS_CSV)
    t = step("Raw targets file", t)
    t = step("Drop films with no US opening figure", t.dropna(subset=["opening_domestic"]))
    t = step("Drop opening <= 0", t[t.opening_domestic > 0])
    t = step("Dedupe by TMDB id", t.drop_duplicates("tmdb_id"))
    if (t.tmdb_id == HOLDOUT_TMDB_ID).any():
        raise SystemExit("Hold-out film found in the targets file; it must not be.")

    tm = {int(i): load_tmdb(int(i)) for i in t.tmdb_id}
    t = step("Drop films with no TMDB record", t[t.tmdb_id.map(lambda i: tm[int(i)] is not None)])

    # Join checks: IMDb id, title and year must agree between the targets and TMDB.
    t = t.copy()
    t["tmdb_imdb"] = t.tmdb_id.map(lambda i: tm[i].get("imdb_id"))
    t = step("Drop IMDb id mismatch between targets and TMDB",
             t[t.imdb_id.isna() | t.tmdb_imdb.isna() | (t.imdb_id == t.tmdb_imdb)])
    t = step("Drop rows whose IMDb id appears more than once",
             t[t.imdb_id.isna() | ~t.imdb_id.duplicated(keep=False)])
    rel = t.tmdb_id.map(lambda i: us_release(tm[i]))
    t["release_date"] = [r[0] for r in rel]
    t["cert"] = [r[1] for r in rel]
    t["title_ok"] = [title_match(a, tm[i]) for a, i in zip(t.title, t.tmdb_id)]
    t = step("Drop films with no release date", t[t.release_date.notna()])
    t = step("Drop year mismatch (US release year vs targets year differs by >1)",
             t[(t.release_date.dt.year - t.release_year).abs() <= 1])
    t = step("Drop title mismatch (not similar to, or contained in, the TMDB title)", t[t.title_ok])
    t = step("Drop opening greater than total US gross",
             t[t.total_domestic.isna() | (t.opening_domestic <= t.total_domestic)])
    t = step("Drop releases from 1 March 2020 to 31 December 2021 (cinema closures)",
             t[~t.release_date.between(*PANDEMIC)])

    # Hold-out film: features only. Its box office is never loaded.
    hm = load_tmdb(HOLDOUT_TMDB_ID)
    hd, hc = us_release(hm)
    hold = pd.DataFrame([{"tmdb_id": HOLDOUT_TMDB_ID, "title": hm["title"], "release_year": hd.year,
                          "release_date": hd, "cert": hc, "opening_domestic": np.nan,
                          "imdb_id": hm.get("imdb_id")}])
    tm[HOLDOUT_TMDB_ID] = hm

    cols = ["tmdb_id", "title", "release_year", "release_date", "cert", "opening_domestic",
            "total_domestic", "imdb_id"]
    allf = pd.concat([t[cols], hold.reindex(columns=cols)], ignore_index=True)
    allf["is_holdout"] = allf.tmdb_id == HOLDOUT_TMDB_ID
    f = features(allf, tm, cpi_factors())

    f[~f.is_holdout].drop(columns="is_holdout").to_csv(PROCESSED / "films.csv", index=False)
    f[f.is_holdout].drop(columns=["is_holdout", "opening_domestic", "opening_real",
                                  "log_opening_real", "total_domestic"]
                         ).to_csv(PROCESSED / "holdout.csv", index=False)
    pd.DataFrame(log).to_csv(PROCESSED / "filter_log.csv", index=False)
    print(f"\nSaved {int((~f.is_holdout).sum())} films and 1 hold-out row.")


def features(df, tm, cpi):
    df = df.sort_values("release_date").reset_index(drop=True)
    yr = df.release_date.dt.year
    fac = yr.map(cpi).fillna(1.0)  # years after the base year (none expected) stay nominal
    df["cpi_factor"] = fac
    df["opening_real"] = df.opening_domestic * fac
    df["log_opening_real"] = np.log(df.opening_real)

    m = df.tmdb_id.map(tm)
    budget = m.map(lambda x: x.get("budget") or 0).astype(float)
    budget[budget < 10_000] = np.nan  # TMDB uses 0 (and sometimes tiny values) for unknown
    df["budget_nominal"] = budget
    df["log_budget_real"] = np.log(budget * fac)
    df["budget_known"] = budget.notna().astype(int)
    rt = m.map(lambda x: x.get("runtime") or np.nan).astype(float)
    df["runtime"] = rt.where(rt >= 40)
    df["month"] = df.release_date.dt.month
    df["weekday"] = df.release_date.dt.weekday
    df["holiday_window"] = df.release_date.map(holiday_window)
    df["summer"] = df.month.isin([5, 6, 7, 8]).astype(int)
    g = m.map(lambda x: {d["name"] for d in x.get("genres", [])})
    for name in GENRES:
        df["genre_" + norm(name).replace(" ", "_")] = g.map(lambda s: int(name in s))
    df["rating"] = df.cert.where(df.cert.isin(RATINGS), "Other/unrated")
    df["studio"] = m.map(studio_group)
    df["original_language_en"] = m.map(lambda x: int(x.get("original_language") == "en"))

    # Franchise features from the TMDB collection, ordered by release date.
    opening_by_id = dict(zip(df.tmdb_id, df.log_opening_real))  # hold-out is NaN
    coll_rows = []
    for mi, d in zip(m, df.release_date):
        c = mi.get("belongs_to_collection")
        cobj = load_collection(c["id"]) if c else None
        if not cobj:
            coll_rows.append((0, 1, np.nan, np.nan))
            continue
        parts = [(pd.Timestamp(p["release_date"]), p["id"]) for p in cobj.get("parts", [])
                 if p.get("release_date") and p["id"] != mi["id"]]
        earlier = sorted(p for p in parts if p[0] < d)
        if not earlier:
            coll_rows.append((1, 1, np.nan, np.nan))
            continue
        pdate, pid = earlier[-1]
        coll_rows.append((1, len(earlier) + 1, opening_by_id.get(pid, np.nan), (d - pdate).days))
    cr = pd.DataFrame(coll_rows, columns=["in_collection", "sequel_number",
                                          "prev_log_opening_real", "days_since_prev"])
    df = pd.concat([df, cr], axis=1)
    df["is_sequel"] = (df.sequel_number > 1).astype(int)

    # Director and top-3 cast track record, using only films released earlier.
    hist = {}  # person id -> list of (date, log opening)
    def prior(pid, d):
        v = [y for (dd, y) in hist.get(pid, []) if dd < d and not np.isnan(y)]
        return (np.mean(v) if v else np.nan, len(v))

    dir_mean, dir_n, cast_mean, cast_max, cast_n = [], [], [], [], []
    for mi, d, y in zip(m, df.release_date, df.log_opening_real):
        cred = mi.get("credits", {})
        dirs = [c["id"] for c in cred.get("crew", []) if c.get("job") == "Director"][:2]
        cast = [c["id"] for c in sorted(cred.get("cast", []), key=lambda c: c.get("order", 99))[:3]]
        dp = [prior(p, d) for p in dirs]
        dm = [x[0] for x in dp if x[1]]
        dir_mean.append(np.mean(dm) if dm else np.nan)
        dir_n.append(sum(x[1] for x in dp))
        cp = [prior(p, d) for p in cast]
        cm = [x[0] for x in cp if x[1]]
        cast_mean.append(np.mean(cm) if cm else np.nan)
        cast_max.append(np.max(cm) if cm else np.nan)
        cast_n.append(sum(x[1] for x in cp))
        for p in set(dirs) | set(cast):
            hist.setdefault(p, []).append((d, y))
    df["director_prior_log_opening"] = dir_mean
    df["director_prior_films"] = dir_n
    df["cast_prior_log_opening_mean"] = cast_mean
    df["cast_prior_log_opening_max"] = cast_max
    df["cast_prior_films"] = cast_n
    return df.drop(columns=["cert"])


if __name__ == "__main__":
    main()
