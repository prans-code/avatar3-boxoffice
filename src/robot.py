"""Weekly robot: forecast upcoming US releases, look for actual openings, update the dashboard.

    python -I src/robot.py              (GitHub Actions runs this every Monday)
    python -I src/robot.py --no-news    (skip the news search)

Plain Python standard library only, so the GitHub Action needs no installs.

1. Films: the most popular upcoming wide US cinema releases on TMDB (next 183 days), plus
   every film in data/forecasts/watchlist.csv.
2. Forecast each one with src/forecaster.py (the main model if TMDB lists a budget,
   else the no-budget twin) and append a dated row to
   data/forecasts/forecast_log.csv. One row per film per run date; the log is never
   rewritten, so it is a public record of what was forecast and when.
3. For films that opened 3 to 30 days ago and have no confirmed actual, search news
   headlines (src/news.py) and record a figure as "provisional" in
   data/forecasts/actuals.csv. A person changes it to "confirmed" (or "rejected").
4. Write dashboard/forecasts.json for the dashboard.

The TMDB key comes from the TMDB_API_KEY environment variable (a GitHub secret in the
Action, a Windows user variable locally). It is never printed or written to disk.
"""
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
from common import tmdb_key
from forecaster import Forecaster

ROOT = Path(__file__).resolve().parents[1]
FC = ROOT / "data" / "forecasts"
LOG = FC / "forecast_log.csv"
ACTUALS = FC / "actuals.csv"
WATCHLIST = FC / "watchlist.csv"
OUT = ROOT / "dashboard" / "forecasts.json"
API = "https://api.themoviedb.org/3"
TOP_N = 30
HORIZON_DAYS = 183
MODEL_VERSION = "2026-12"  # change when the models are retrained; logged as "main-..." or "no-budget-..."

LOG_COLS = ["run_date", "tmdb_id", "title", "us_release", "source", "budget_known", "in_franchise",
            "forecast_musd", "low_musd", "high_musd", "model"]
ACT_COLS = ["tmdb_id", "title", "us_release", "opening_musd", "status", "source_title", "source_url",
            "source_date", "found_on", "note"]

KEY = None


def tmdb(path, **params):
    url = f"{API}{path}?" + urllib.parse.urlencode({"api_key": KEY, **params})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}),
                                        timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:  # never print the URL: it holds the key
            if e.code == 404:
                return None
            wait = float(e.headers.get("Retry-After", 2 ** attempt)) if e.code == 429 else 2 ** attempt
            print(f"  TMDB HTTP {e.code} on {path}, retrying")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  network error ({type(e).__name__}) on {path}, retrying")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"TMDB request failed: {path}")


def read_csv(path, cols):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return [{c: r.get(c, "") for c in cols} for r in csv.DictReader(fh)]


def write_csv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def upcoming(today):
    """TMDB ids of the most popular wide US cinema releases in the next HORIZON_DAYS days."""
    ids = []
    for page in (1, 2, 3):
        res = tmdb("/discover/movie", region="US", with_release_type="3", include_adult="false",
                   sort_by="popularity.desc", page=page, language="en-US",
                   **{"release_date.gte": today.isoformat(),
                      "release_date.lte": (today + timedelta(days=HORIZON_DAYS)).isoformat()})
        ids += [m["id"] for m in (res or {}).get("results", []) if m["id"] not in ids]
        if len(ids) >= TOP_N:
            break
    return ids[:TOP_N]


def watchlist():
    if not WATCHLIST.exists():
        return []
    with WATCHLIST.open(newline="", encoding="utf-8") as fh:
        return [int(r["tmdb_id"]) for r in csv.DictReader(fh) if (r.get("tmdb_id") or "").strip().isdigit()]


def forecast_films(fc, today):
    log = read_csv(LOG, LOG_COLS)
    done = {(r["run_date"], r["tmdb_id"]) for r in log}
    logged = {r["tmdb_id"] for r in log}
    wl = watchlist()
    targets = [(i, "watchlist") for i in wl] + [(i, "top") for i in upcoming(today) if i not in wl]
    added = 0
    for mid, source in targets:
        if (today.isoformat(), str(mid)) in done:
            continue
        m = tmdb(f"/movie/{mid}", append_to_response="credits,release_dates", language="en-US")
        if not m:
            print(f"  {mid}: not found on TMDB")
            continue
        coll = None
        if m.get("belongs_to_collection"):
            coll = tmdb(f"/collection/{m['belongs_to_collection']['id']}", language="en-US")
        try:
            f, info = fc.features(m, coll)
        except ValueError:
            print(f"  {mid}: no release date, skipped")
            continue
        if info["us_release"] <= today.isoformat():
            continue  # already released: only forecasts made before release count
        p = fc.predict(f)
        log.append({"run_date": today.isoformat(), "tmdb_id": str(mid), "title": info["title"],
                    "us_release": info["us_release"], "source": source, "budget_known": f["budget_known"],
                    "in_franchise": f["in_collection"], "forecast_musd": f"{p['forecast']:.1f}",
                    "low_musd": f"{p['low']:.1f}", "high_musd": f"{p['high']:.1f}", "model": f"{p['model']}-{MODEL_VERSION}"})
        added += 1
        print(f"  {info['us_release']}  {info['title']}: ${p['forecast']:.1f}M "
              f"(80% ${p['low']:.1f}M to ${p['high']:.1f}M, {p['model']} model)")
    log.sort(key=lambda r: (r["run_date"], r["us_release"], str(r["tmdb_id"])))
    write_csv(LOG, LOG_COLS, log)
    print(f"Forecast log: {added} new rows, {len(log)} in total.")
    return log


def find_actuals(log, today):
    from news import search_opening  # imported here so --no-news runs without it
    acts = read_csv(ACTUALS, ACT_COLS)
    have = {r["tmdb_id"] for r in acts if r["status"] in ("provisional", "confirmed", "rejected")}
    films = {}
    for r in log:
        films[r["tmdb_id"]] = r
    for tid, r in films.items():
        rel = date.fromisoformat(r["us_release"])
        if tid in have or not (today - timedelta(days=30) <= rel <= today - timedelta(days=3)):
            continue
        hit = search_opening(r["title"], rel)
        if hit:
            acts.append({"tmdb_id": tid, "title": r["title"], "us_release": r["us_release"],
                         "opening_musd": f"{hit['musd']:.1f}", "status": "provisional",
                         "source_title": hit["title"], "source_url": hit["url"], "source_date": hit["date"],
                         "found_on": today.isoformat(), "note": hit["note"]})
            print(f"  actual found (provisional): {r['title']} ${hit['musd']:.1f}M, {hit['url']}")
        time.sleep(6)  # GDELT asks for no more than one request every 5 seconds
    write_csv(ACTUALS, ACT_COLS, acts)
    return acts


def build_json(log, acts, today):
    act = {a["tmdb_id"]: a for a in acts if a["status"] in ("provisional", "confirmed")}
    films = {}
    for r in log:
        if r["run_date"] >= r["us_release"]:
            continue
        f = films.setdefault(r["tmdb_id"], {"id": int(r["tmdb_id"]), "title": r["title"], "history": []})
        f.update(release=r["us_release"], source=r["source"], budget_known=int(r["budget_known"]),
                 franchise=int(r["in_franchise"]), model=r["model"].rsplit("-", 2)[0])
        f["history"].append([r["run_date"], float(r["forecast_musd"]), float(r["low_musd"]), float(r["high_musd"])])
    for tid, f in films.items():
        last = f["history"][-1]
        f.update(first_forecast=f["history"][0][0], forecast=last[1], low=last[2], high=last[3])
        a = act.get(tid)
        if a:
            f["actual"] = {"musd": float(a["opening_musd"]), "status": a["status"], "url": a["source_url"],
                           "source": a["source_title"], "date": a["source_date"]}
    data = {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "model": MODEL_VERSION,
            "films": sorted(films.values(), key=lambda f: f["release"])}
    OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"dashboard/forecasts.json: {len(films)} films.")


def main():
    global KEY
    KEY = tmdb_key()
    today = date.today()
    fc = Forecaster()
    log = forecast_films(fc, today)
    acts = read_csv(ACTUALS, ACT_COLS) if "--no-news" in sys.argv else find_actuals(log, today)
    build_json(log, acts, today)


if __name__ == "__main__":
    main()
