"""Forecast any film's US opening weekend from its TMDB record, in plain Python.

Used by the weekly robot (src/robot.py). It needs no numpy, pandas or LightGBM:
  * the model is models/forecaster.json, the final LightGBM trees exported by
    src/dashboard.py (the same trees the dashboard's what-if tool runs);
  * film history comes from models/lookups.json (src/lookups.py), with box-office
    figures rounded;
  * the features copy src/build.py rule for rule. tests/check_forecaster.py checks
    that both give the same features and forecasts.

The forecast is in 2025 US dollars (the model's unit). Films released after 2025
have no CPI adjustment, as in build.py.
"""
import json
import math
import re
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_JSON = ROOT / "models" / "forecaster.json"
NOBUDGET_JSON = ROOT / "models" / "forecaster_nobudget.json"  # src/train_nobudget.py
LOOKUPS_JSON = ROOT / "models" / "lookups.json"

# Copied from src/build.py; tests/check_forecaster.py fails if they drift apart.
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
          "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
          "Science Fiction", "Thriller", "War", "Western"]
RATINGS = ["G", "PG", "PG-13", "R"]
STUDIO_RULES = [
    ("Disney", r"walt disney|disney|pixar|marvel studios|lucasfilm|20th century studios|searchlight"),
    ("Fox", r"twentieth century fox|20th century fox|fox 2000|fox searchlight"),
    ("Warner", r"warner bros|new line|dc films|dc entertainment|legendary"),
    ("Universal", r"universal|illumination|focus features|dreamworks animation"),
    ("Sony", r"columbia pictures|sony pictures|screen gems|tristar|tri-star"),
    ("Paramount", r"paramount|nickelodeon movies"),
    ("Lionsgate", r"lionsgate|lions gate|summit entertainment"),
]


def norm(t):
    t = str(t).lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def us_release(m):
    """Earliest US theatrical date and first US certificate, else TMDB's primary date."""
    d, cert = None, None
    for country in (m.get("release_dates") or {}).get("results", []):
        if country.get("iso_3166_1") != "US":
            continue
        rels = sorted(country.get("release_dates", []), key=lambda r: r["release_date"])
        theatrical = [r for r in rels if r.get("type") in (2, 3)]
        if theatrical:
            d = theatrical[0]["release_date"][:10]
        certs = [r["certification"].strip() for r in rels if (r.get("certification") or "").strip()]
        cert = certs[0] if certs else None
    if d is None and m.get("release_date"):
        d = m["release_date"][:10]
    return (date.fromisoformat(d) if d else None), cert


def studio_group(m):
    for c in m.get("production_companies") or []:
        for group, pat in STUDIO_RULES:
            if re.search(pat, (c.get("name") or "").lower()):
                return group
    return "Other"


def thanksgiving(y):
    nov1 = date(y, 11, 1)
    return nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21)


def memorial_day(y):
    may31 = date(y, 5, 31)
    return may31 - timedelta(days=may31.weekday())


def holiday_window(d):
    y = d.year
    windows = [
        (memorial_day(y) - timedelta(days=6), memorial_day(y)),
        (date(y, 6, 28), date(y, 7, 6)),
        (thanksgiving(y) - timedelta(days=3), thanksgiving(y) + timedelta(days=3)),
        (date(y, 12, 15), date(y, 12, 31)),
    ]
    return int(any(a <= d <= b for a, b in windows))


class Forecaster:
    def __init__(self, model_path=MODEL_JSON, lookups_path=LOOKUPS_JSON, nobudget_path=NOBUDGET_JSON):
        self.model = json.loads(Path(model_path).read_text(encoding="utf-8"))
        nb = Path(nobudget_path) if nobudget_path else None
        self.nobudget = json.loads(nb.read_text(encoding="utf-8")) if nb and nb.exists() else None
        lk = json.loads(Path(lookups_path).read_text(encoding="utf-8"))
        self.cpi = {int(k): v for k, v in lk["cpi"].items()}
        self.people = {int(k): [(date.fromisoformat(d), y) for d, y in v] for k, v in lk["people"].items()}
        self.films = {int(k): y for k, y in lk["films"].items()}

    # ----- features: one film, the same rules as src/build.py -----
    def features(self, m, collection=None):
        """Return (features dict, info dict). `m` is a TMDB movie with credits and release_dates."""
        d, cert = us_release(m)
        if d is None:
            raise ValueError("no release date")
        fac = self.cpi.get(d.year, 1.0)
        f = {}
        budget = float(m.get("budget") or 0)
        budget = budget if budget >= 10_000 else None
        f["log_budget_real"] = math.log(budget * fac) if budget else None
        f["budget_known"] = int(budget is not None)
        rt = m.get("runtime") or None
        f["runtime"] = float(rt) if rt and rt >= 40 else None
        f["month"] = d.month
        f["weekday"] = d.weekday()
        f["holiday_window"] = holiday_window(d)
        f["summer"] = int(d.month in (5, 6, 7, 8))
        names = {g.get("name") for g in m.get("genres") or []}
        for g in GENRES:
            f["genre_" + norm(g).replace(" ", "_")] = int(g in names)
        f["rating"] = cert if cert in RATINGS else "Other/unrated"
        f["studio"] = studio_group(m)
        f["original_language_en"] = int(m.get("original_language") == "en")

        # franchise: previous part of the TMDB collection released before this film
        prev = None
        f.update(in_collection=0, sequel_number=1, prev_log_opening_real=None, days_since_prev=None)
        if m.get("belongs_to_collection") and collection:
            f["in_collection"] = 1
            parts = sorted((date.fromisoformat(p["release_date"][:10]), p["id"])
                           for p in collection.get("parts", [])
                           if p.get("release_date") and p["id"] != m["id"])
            earlier = [p for p in parts if p[0] < d]
            if earlier:
                pdate, pid = earlier[-1]
                prev = {"id": pid, "date": pdate.isoformat(), "title": next(
                    (p.get("title") for p in collection["parts"] if p["id"] == pid), None)}
                f["sequel_number"] = len(earlier) + 1
                f["prev_log_opening_real"] = self.films.get(pid)
                f["days_since_prev"] = (d - pdate).days
        f["is_sequel"] = int(f["sequel_number"] > 1)

        # director and top-3 cast: mean log opening of their films released earlier
        cred = m.get("credits") or {}
        dirs = [c["id"] for c in cred.get("crew", []) if c.get("job") == "Director"][:2]
        cast = [c["id"] for c in sorted(cred.get("cast", []), key=lambda c: c.get("order", 99))[:3]]

        def prior(pid):
            v = [y for (dd, y) in self.people.get(pid, []) if dd < d and y is not None]
            return (sum(v) / len(v) if v else None, len(v))

        dp = [prior(p) for p in dirs]
        dm = [x[0] for x in dp if x[1]]
        f["director_prior_log_opening"] = sum(dm) / len(dm) if dm else None
        f["director_prior_films"] = sum(x[1] for x in dp)
        cp = [prior(p) for p in cast]
        cm = [x[0] for x in cp if x[1]]
        f["cast_prior_log_opening_mean"] = sum(cm) / len(cm) if cm else None
        f["cast_prior_log_opening_max"] = max(cm) if cm else None
        f["cast_prior_films"] = sum(x[1] for x in cp)

        info = {"tmdb_id": m["id"], "title": m.get("title"), "us_release": d.isoformat(),
                "budget_usd": budget, "previous": prev}
        return f, info

    # ----- the exported LightGBM trees -----
    @staticmethod
    def _tree(tr, x):
        if not tr["n"]:
            return tr["v"][0]
        i = 0
        while True:
            feat, thr, flags, left_i, right_i = tr["n"][i]
            fv0 = x[feat]
            cat, def_left, miss = flags & 1, (flags >> 1) & 1, (flags >> 2) & 3
            if cat:
                if fv0 is None or (isinstance(fv0, float) and math.isnan(fv0)):
                    left = False if miss == 2 else 0 in thr
                else:
                    left = fv0 >= 0 and int(fv0) in thr
            else:
                fv = math.nan if fv0 is None else float(fv0)
                if miss != 2 and math.isnan(fv):
                    fv = 0.0
                if (miss == 1 and abs(fv) <= 1e-35) or (miss == 2 and math.isnan(fv)):
                    left = bool(def_left)
                else:
                    left = fv <= thr
            nxt = left_i if left else right_i
            if nxt < 0:
                return tr["v"][~nxt]
            i = nxt

    @staticmethod
    def _encode(model, f):
        cats = model["cats"]
        return [(cats[k].index(f[k]) if f[k] in cats[k] else -1) if k in cats else f.get(k)
                for k in model["features"]]

    def predict(self, f, which=None):
        """Forecast and 80% interval in US$ millions (2025 dollars).

        Uses the main model when the budget is known, else the no-budget twin (if loaded).
        """
        if which is None:
            which = "main" if f.get("budget_known") or not self.nobudget else "no-budget"
        model = self.model if which == "main" else self.nobudget
        x = self._encode(model, f)
        ens = lambda trees: sum(self._tree(t, x) for t in trees)
        p, a, b = ens(model["point"]), ens(model["lo"]), ens(model["hi"])
        q = model["q"]
        return {"forecast": math.exp(p) / 1e6, "low": math.exp(min(a, b) - q) / 1e6,
                "high": math.exp(max(a, b) + q) / 1e6, "model": which}
