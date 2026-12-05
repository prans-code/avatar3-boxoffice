"""Find a film's reported US opening weekend in news headlines (GDELT), as a suggestion.

    python -I src/news.py "Film title" 2026-11-20      (try it by hand)

Uses the free GDELT DOC 2.0 API (no key): https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
Only headlines are read; no article pages are downloaded. A figure is kept only when
several things agree: the headline names the film, talks about an opening, debut or
weekend, gives a dollar figure in millions, and does not talk about worldwide,
international or projected numbers. The most common figure across matching
headlines wins. The result is always "provisional" until a person confirms it.
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date, datetime, timedelta

API = "https://api.gdeltproject.org/api/v2/doc/doc"
UA = {"User-Agent": "boxoffice-forecast-robot/1.0 (research; github.com/prans-code/avatar3-boxoffice)"}
WANT = re.compile(r"\b(open(s|ing|ed)?|debut(s|ed)?|bow(s|ed)?|launch(es|ed)?|weekend|kicks? off)\b", re.I)
AVOID = re.compile(r"\b(global(ly)?|worldwide|international|overseas|china|chinese|tracking|track|projected?|"
                   r"projections?|forecasts?|expected|eyes|eyeing|aims?|could|may|preview|previews|thursday|"
                   r"friday|second|third|cumulative|total|lifetime|crore|cr)\b", re.I)
MONEY = re.compile(r"\$\s?(\d{1,3}(?:\.\d{1,2})?)\s?(?:million|mln|m)\b", re.I)


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower().replace("&", "and")).strip()


def short_title(title):
    """The part before a colon, if long enough: headlines often drop subtitles."""
    head = norm(title.split(":")[0])
    return head if len(head) >= 4 else norm(title)


def search_opening(title, release):
    """Return {musd, title, url, date, note} or None."""
    start = release + timedelta(days=1)
    end = min(release + timedelta(days=12), date.today())
    if end <= start:
        return None
    q = f'"{short_title(title)}" (opening OR debut OR weekend) "box office" sourcelang:english'
    params = {"query": q, "mode": "artlist", "format": "json", "maxrecords": 100, "sort": "datedesc",
              "startdatetime": start.strftime("%Y%m%d000000"), "enddatetime": end.strftime("%Y%m%d235959")}
    try:
        with urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=UA),
                                    timeout=40) as r:
            body = r.read().decode("utf-8", "replace")
        arts = json.loads(body).get("articles", []) if body.strip().startswith("{") else []
    except Exception as e:  # news search is best effort; never stop the robot
        print(f"  news search failed for {title}: {type(e).__name__}")
        return None
    return pick(title, arts)


def pick(title, arts):
    """Choose the reported opening from GDELT article records (url, title, seendate)."""
    key = short_title(title)
    hits = []
    for a in arts:
        h = a.get("title") or ""
        if key not in norm(h) or not WANT.search(h) or AVOID.search(h):
            continue
        nums = MONEY.findall(h)
        if len(nums) != 1:  # several figures in one headline: too ambiguous
            continue
        hits.append((round(float(nums[0]), 1), a))
    if not hits:
        return None
    counts = Counter(v for v, _ in hits)
    best, n = counts.most_common(1)[0]
    art = next(a for v, a in hits if v == best)
    seen = datetime.strptime(art["seendate"][:8], "%Y%m%d").date().isoformat()
    return {"musd": best, "title": art["title"].strip(), "url": art["url"], "date": seen,
            "note": f"{n} of {len(hits)} matching headlines give this figure"}


if __name__ == "__main__":
    print(search_opening(sys.argv[1], date.fromisoformat(sys.argv[2])))
