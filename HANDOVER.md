# Handover

What this project is, how it fits together and what to watch for. Last updated 29 December 2026.

## In one paragraph

A forecast of *Avatar: Fire and Ash*'s US opening weekend made before release, a rebuilt model that explains why it missed, and a weekly job that forecasts upcoming films and logs each forecast with its date. The first two parts are finished. The weekly job is live. The [README](README.md) holds the results, the method and the commands.

## Where things are

| Part | What it does |
|---|---|
| `archive/` | The original notebooks from 16 December 2025. Never change them: they are the dated evidence |
| `src/fetch.py`, `build.py`, `train.py`, `evaluate.py` | The pipeline, in that order. `evaluate.py` also refreshes the dashboard's data through `dashboard.py` |
| `src/train_nobudget.py`, `src/lookups.py` | The second model, for films with no listed budget, and the rounded table of past openings |
| `src/robot.py` | The weekly job. It uses `forecaster.py` and `news.py` and needs no installs |
| `data/forecasts/` | The forecast log, the actual openings found, and a watchlist of extra films |
| `dashboard/` | The page. `forecaster.js` is the browser copy of `src/forecaster.py`: change both together |
| `relay/` | A Cloudflare Worker that hides the TMDB key for "Forecast any film" |
| `sample/` | Made-up films, to try the pipeline without a key |

## What runs by itself

- **Mondays, 07:00 UTC:** `.github/workflows/weekly-forecasts.yml` adds forecasts, looks for actual openings and commits to `main`. Pull before you push.
- **Publishing:** Vercel and GitHub Pages both publish from `main`, so anything merged goes live.
- **The relay does not follow `main`.** After changing `relay/worker.js`, publish it with `npx wrangler deploy`.

The TMDB key is stored twice: as a repository secret for the weekly job, and as a Cloudflare secret for the relay. It never goes in a file.

## What is not in this repository

The box-office targets file, the raw TMDB downloads and the processed film tables stay on the author's computer, because their sources do not allow republishing. Without them the real pipeline and `tests/check_forecaster.py` cannot run. `sample/run_sample.py` and `tests/check_news.py` can.

## Rules to keep

- Rows are only ever added to `forecast_log.csv`. Never edit or delete one.
- Only forecasts made before a film's release count.
- An opening found in the news is `provisional` until a person checks it and changes it to `confirmed` or `rejected` in `actuals.csv`.
- The rebuilt *Avatar* model is hindsight and is always described that way.
- After retraining, change `MODEL_VERSION` in `src/robot.py`.

## Known limits and open items

- **No actual openings recorded yet.** In the 28 December 2026 run, the news search failed for seven of the ten films that were due a check, found nothing for the other three, and the run still showed as passed. The job looks for a film only from 3 to 30 days after release, so openings from mid-December need adding to `actuals.csv` by hand if the search keeps failing. The run's log in the Actions tab says which searches failed.
- Nothing runs the headline check automatically on `main`. A workflow that does is ready on the branch `add-test-ci`, not merged.
- `relay/README.md` says only the GitHub Pages address may use the relay. The code also allows the Vercel address, and the code is right.
