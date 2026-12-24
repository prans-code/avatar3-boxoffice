"""Shared paths and constants for the pipeline."""
import os
import subprocess
from pathlib import Path

# sample/run_sample.py sets BOXOFFICE_ROOT, so its made-up results never overwrite the real ones.
ROOT = Path(os.environ.get("BOXOFFICE_ROOT") or Path(__file__).resolve().parents[1])
DATA = ROOT / "data"
RAW = DATA / "raw"
TMDB_RAW = RAW / "tmdb"
PROCESSED = DATA / "processed"
CHARTS = ROOT / "charts"
MODELS = ROOT / "models"
DASHBOARD = ROOT / "dashboard"

TARGETS_CSV = ROOT / "boxoffice_targets_template.csv"

# Hold-out case. Its box office is never read by the pipeline; the actual figure
# appears only in evaluate.py, after every model has been trained and frozen.
HOLDOUT_TMDB_ID = 83533          # Avatar: Fire and Ash
HOLDOUT_ACTUAL_OPENING = 89_000_000  # Disney, 22 December 2025 (see README)
HOLDOUT_ACTUAL_SOURCE = "https://thewaltdisneycompany.com/news/avatar-fire-ash-opening-weekend/"

CPI_BASE_YEAR = 2025
TENTPOLE_BUDGET = 150_000_000  # nominal USD

for p in (TMDB_RAW, PROCESSED, CHARTS, MODELS):
    p.mkdir(parents=True, exist_ok=True)


def tmdb_key() -> str:
    """Return the TMDB API key from the process env, else the Windows user env.

    The key is never printed, logged or written to disk.
    """
    key = os.environ.get("TMDB_API_KEY")
    if not key and os.name == "nt":
        try:
            key = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[Environment]::GetEnvironmentVariable('TMDB_API_KEY','User')"],
                capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            key = None
    if not key:
        raise SystemExit("TMDB_API_KEY is not set. See README, 'How to run'.")
    return key
