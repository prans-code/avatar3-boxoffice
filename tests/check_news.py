"""Offline check of the headline reader in src/news.py (no network).

    python -I tests/check_news.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from news import pick  # noqa: E402


def art(t, d="20251221T200000Z"):
    return {"title": t, "url": "https://example.org/" + str(abs(hash(t))), "seendate": d}


cases = [
    ("Avatar: Fire and Ash", [
        art("Box Office: 'Avatar: Fire and Ash' Kicks Off With $88 Million Domestic Debut"),
        art("Avatar Fire and Ash opens to $89 million in North America"),
        art("Avatar: Fire and Ash launches with $345 million worldwide"),             # worldwide: skip
        art("Avatar 3 tracking for $100 million opening weekend"),                   # tracking: skip
        art("'Avatar: Fire and Ash' heats up the box office with $89 million opening"),
    ], 89.0),
    ("Hexed", [art("The Hunger Game dominates Thanksgiving box office while Disney Hexed starts slow")], None),
    ("Wicked: For Good", [art("Wicked For Good opens to $150M; Zootopia 2 adds $96M")], None),  # two figures: skip
]
ok = True
for title, arts, want in cases:
    got = pick(title, arts)
    val = got["musd"] if got else None
    print(f"{title}: {val} (want {want})")
    ok &= val == want
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
