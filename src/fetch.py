"""Step 1: download TMDB metadata and CPI, with on-disk caching and rate limiting.

    python -I src/fetch.py

Every response is cached as JSON under data/raw/ (git-ignored), so a re-run
only requests what is missing. The API key is sent as a request parameter and
is never printed; error messages show the HTTP status only.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
from common import HOLDOUT_TMDB_ID, RAW, TARGETS_CSV, TMDB_RAW, tmdb_key

API = "https://api.themoviedb.org/3"
FRED_CPI = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
MAX_PER_SECOND = 20  # TMDB allows roughly 40-50; stay well below
WORKERS = 6


class RateLimiter:
    def __init__(self, per_second):
        self.gap, self.next, self.lock = 1.0 / per_second, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


limiter = RateLimiter(MAX_PER_SECOND)
session = requests.Session()
KEY = None


def get(path, params=None, retries=5):
    """GET a TMDB path. Returns parsed JSON, or None for 404."""
    for attempt in range(retries):
        limiter.wait()
        try:
            r = session.get(f"{API}{path}", params={"api_key": KEY, **(params or {})}, timeout=30)
        except requests.RequestException as e:  # message may contain the URL; show type only
            print(f"  network error ({type(e).__name__}) on {path}, retrying")
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 2)))
            continue
        print(f"  HTTP {r.status_code} on {path}, retrying")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {path}")


def cached(name, path, params=None):
    f = TMDB_RAW / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = get(path, params)
    f.write_text(json.dumps(data if data is not None else {"_missing": True}), encoding="utf-8")
    return data


def fetch_movie(mid):
    return cached(f"movie_{mid}", f"/movie/{mid}",
                  {"append_to_response": "credits,release_dates", "language": "en-US"})


def fetch_collection(cid):
    return cached(f"collection_{cid}", f"/collection/{cid}", {"language": "en-US"})


def run_pool(fn, ids, label):
    ids = list(ids)
    done = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for _ in ex.map(fn, ids):
            done += 1
            if done % 500 == 0 or done == len(ids):
                print(f"  {label}: {done}/{len(ids)}")


def main():
    global KEY
    KEY = tmdb_key()
    ids = pd.read_csv(TARGETS_CSV)["tmdb_id"].dropna().astype(int).unique().tolist()
    ids.append(HOLDOUT_TMDB_ID)
    print(f"Movies to fetch or read from cache: {len(ids)}")
    run_pool(fetch_movie, ids, "movies")

    coll = set()
    for mid in ids:
        m = json.loads((TMDB_RAW / f"movie_{mid}.json").read_text(encoding="utf-8"))
        if m.get("belongs_to_collection"):
            coll.add(m["belongs_to_collection"]["id"])
    print(f"Collections to fetch or read from cache: {len(coll)}")
    run_pool(fetch_collection, sorted(coll), "collections")

    cpi = RAW / "cpi_cpiaucns.csv"
    if not cpi.exists():
        r = requests.get(FRED_CPI, timeout=60)
        r.raise_for_status()
        cpi.write_text(r.text, encoding="utf-8")
    print("CPI series cached.")


if __name__ == "__main__":
    main()
