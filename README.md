# Forecasting a film's US opening weekend: *Avatar: Fire and Ash* as a dated test

I forecast *Avatar: Fire and Ash*'s US opening weekend before it was released, wrote the forecast down, and compared it with what actually happened. Then I rebuilt the model to find out why the forecast was wrong.

The project has two parts:

1. **The pre-release forecast.** Uploaded to GitHub on 16 December 2025, three days before release on 19 December 2025.
2. **The post-mortem.** A cleaner model rebuilt in December 2026, **after** the result was known, to find out what went wrong.

**Actual US opening weekend (19 to 21 December 2025): US$89.0 million** ([The Walt Disney Company, 22 December 2025](https://thewaltdisneycompany.com/news/avatar-fire-ash-opening-weekend/)).

**[Open the live dashboard](https://avatar3-boxoffice.vercel.app/)**: the story, the technical detail, weekly forecasts for upcoming films, and a forecast for any film: search for one, or pick from the most anticipated films coming to US cinemas in the next 12 months. Also on [GitHub Pages](https://prans-code.github.io/avatar3-boxoffice/dashboard/).

![Avatar films: US opening weekends](charts/avatar_franchise.png)

---

## Part 1: the pre-release forecast (16 December 2025)

The original notebooks are kept unchanged in [`archive/`](archive/). GitHub's commit record shows they were uploaded on 16 December 2025. They contain four different figures for the same film:

> **About the date.** On 6 December 2026 I rewrote this repository's history to remove a box-office data file I am not allowed to republish, and my personal email address. File contents and commit dates are unchanged, but every commit got a new ID. The original upload was commit `1c644d34161d8973521afcb4efbe78c6d0a16234`, made through GitHub's web upload at 12:41 UTC on 16 December 2025. GitHub showed it as "Verified", meaning GitHub itself signed it. A rewrite cannot keep that signature. Two independent records remain: the Internet Archive's copies of the [original file list](https://web.archive.org/web/20261206070649/https://github.com/prans-code/avatar3-boxoffice/tree/1c644d34161d8973521afcb4efbe78c6d0a16234) and [original commit](https://web.archive.org/web/20261206070731/https://github.com/prans-code/avatar3-boxoffice/commit/1c644d34161d8973521afcb4efbe78c6d0a16234), both saved before the rewrite, and the repository's creation date on GitHub (16 December 2025).

| Where it appears | Forecast | Error against US$89.0M |
|---|---|---|
| Written summary in the notebook | US$139M | +56% |
| Printed result of the main model's code | US$269.3M | +203% |
| Bear, base and bull scenarios | US$254.6M to US$258.2M | +186% to +190% |
| Stacked model in the second notebook | US$16.1M | −82% |

I can no longer say which of these I stood behind. That is itself the first lesson: a forecast only counts if one figure is written down, with its date and the exact code that produced it.

**What else was wrong with the original work:**

- **The text and the code disagree.** The text describes an XGBoost and CatBoost ensemble, time-series cross-validation and an error of 0.85 on the log scale. The code that printed US$269.3M is a single XGBoost model tested on a random 80/20 split, and it reports its error in dollars (US$13.1M). The stacked model in the second notebook combines XGBoost, LightGBM and random forest.
- **Random splits leak the future.** Shuffling films before splitting means later films help predict earlier ones. Leakage gives the model a hint about the answer, so it looks more accurate than a real forecast would be.
- **No uncertainty range.** Each forecast was a single figure, with no interval to say how sure it was.

## Part 2: the post-mortem (rebuilt December 2026)

I rebuilt the pipeline from scratch to see whether a careful model would have done better and why every version over-forecast.

> **Read this as hindsight, not a blind test.** The rebuilt model never saw the film's result during training, feature selection or tuning. But I built it knowing the actual figure, and that knowledge can shape choices without meaning to. Only Part 1 is a true pre-release forecast.

| | US opening weekend |
|---|---|
| Rebuilt forecast (LightGBM, chosen on validation) | **US$189.6M** |
| 80% prediction interval | US$50.0M to US$322.1M |
| Actual | **US$89.0M** |
| Error | +US$100.6M (+113%) |

Even the careful rebuild was about twice too high. The actual opening falls inside the 80% interval, near its lower end. The result points to the real limit: the information available before release does not show the drop in audience interest.

### Charts

| | |
|---|---|
| ![Model comparison](charts/model_comparison.png) | ![Predicted against actual](charts/predicted_vs_actual.png) |
| ![Feature importance](charts/feature_importance.png) | ![Drivers of the hold-out forecast](charts/holdout_drivers.png) |

### Data and method

**Sources.** US opening weekend and total US gross for about 175 films a year, 1995 to 2024, come from a public archive dataset on Kaggle. Its figures match Box Office Mojo. Each film is linked by its TMDB id to TMDB metadata: budget, runtime, genres, US certificate, US release dates, cast, director, production companies and franchise ("collection"). Prices are adjusted with the US consumer price index (CPI-U, FRED series CPIAUCNS).

**Cleaning.** Every filter is applied in `src/build.py` and logged to `data/processed/filter_log.csv`.

| Step | Films left |
|---|---|
| Raw targets file | 5,226 |
| Drop films with no US opening figure | 5,093 |
| Drop opening of zero or less | 5,093 |
| Remove duplicate TMDB ids | 5,093 |
| Drop films with no TMDB record | 5,093 |
| Drop IMDb id mismatch between the targets file and TMDB | 5,091 |
| Drop rows whose IMDb id appears more than once | 5,091 |
| Drop films with no release date | 5,091 |
| Drop year mismatch (TMDB's earliest US cinema release more than a year from the targets year) | 5,069 |
| Drop title mismatch (neither similar to nor contained in the TMDB title) | 5,061 |
| Drop opening greater than total US gross | 5,028 |
| Drop releases from 1 March 2020 to 31 December 2021 (cinema closures) | **4,800** |

The year check catches remakes and re-releases joined to the wrong film, for example a 2019 opening attached to the 1994 *The Lion King*.

**Currency.** Openings and budgets are converted to constant 2025 US dollars using annual average CPI-U. The model works in 2025 dollars; errors are reported in nominal dollars of each film's release year. A TMDB budget of 0, or under US$10,000, is treated as missing, with a "budget known" flag. Budget is known for 89% of films.

**Features (pre-release only).**
- Budget and runtime.
- Release timing: month, weekday, summer, and holiday windows (Memorial Day, 4 July, Thanksgiving, Christmas).
- 18 genres, MPAA rating, English-language original, and studio group.
- Franchise: membership, instalment number, the previous instalment's opening, and days since the previous instalment.
- Mean opening and film count for the director and top three cast, computed only from films released earlier.

TMDB vote counts, ratings, popularity and revenue are not used, because they are only known after release.

**Split.** Films are split by US release date. The model trains on films released before 2017 (3,752 films), is tuned on 2017 to February 2020 (561) and tested on 2022 to 2024 (487). The target is the log of the opening in 2025 dollars.

**Models.**
- Three models are compared: a median-by-budget-decile baseline, ridge regression (median imputation with missing flags, one-hot categories) and LightGBM.
- Ridge's penalty and a 192-setting LightGBM grid are chosen on validation log MAE only.
- The models are then refitted on train plus validation and scored once on test.
- The hold-out forecast uses the same settings, refitted on all 4,800 films.
- The 80% interval comes from LightGBM quantile models (10th and 90th percentiles), widened by a conformal correction estimated on out-of-sample films. A conformal correction adjusts the interval so that about 80% of real results land inside it.

### Results

Test set, 2022 to 2024.
- **MAE** is the mean absolute error: the average miss in dollars.
- **MdAPE** is the median absolute percentage error.
- **Tentpoles** are films with a budget of at least US$150M.

| Model | MAE | MdAPE | Tentpole MAE | Tentpole MdAPE | Tentpoles within 25% | *Fire and Ash* forecast |
|---|---|---|---|---|---|---|
| Median by budget decile | US$10.9M | 76.9% | US$45.8M | 57.5% | 27.5% | US$66.7M |
| Ridge regression | US$10.4M | 72.3% | US$47.2M | 49.6% | 27.5% | US$57.8M |
| **LightGBM** | **US$8.2M** | **69.9%** | **US$32.1M** | **38.8%** | **40.0%** | **US$189.6M** |

There are 487 test films, 40 of them tentpoles. The 80% interval contained the actual opening for 78.9% of test films and 80.0% of test tentpoles.

LightGBM is the best model on every measure in the table. For *Fire and Ash*, the simpler models happened to land closer. They are worse across the 40 test tentpoles, though, so one film does not show they are better at this scale.

**Why the forecast was high.**
- **What pushed it up.** SHAP values measure how much each feature moved the forecast up or down. For this film they show the US$350M budget as by far the largest upward push. Next come franchise membership, the studio (Disney), the previous instalment's opening (US$147.5M in 2025 dollars), the long runtime and the director's track record.
- **What pulled it down.** A December release lowers the forecast, because December films tend to open lower relative to their final gross.
- **The drop the model could not see.** In 2025 dollars, the franchise's openings were US$115.6M (2009), US$147.5M (2022) and US$89.0M (2025). None of the pre-release features signals that fall. The model cannot see audience appetite, pre-sales or how a sequel is received before it opens.
- **The same weakness in other films.** The test tentpoles miss in both directions. Soft big-budget sequels were over-forecast (*The Marvels*, *Indiana Jones and the Dial of Destiny*). Breakout hits were under-forecast (*Inside Out 2*, *Moana 2*).

## Part 3: live forecasts for the next films (from December 2026)

Lesson one, applied. Every Monday a GitHub Action ([`.github/workflows/weekly-forecasts.yml`](.github/workflows/weekly-forecasts.yml)) runs [`src/robot.py`](src/robot.py), which:

1. **Picks films.** It takes the 30 most popular wide US cinema releases due in the next six months on TMDB, plus any film listed in [`data/forecasts/watchlist.csv`](data/forecasts/watchlist.csv).
2. **Forecasts them and logs the date.** Each forecast goes into [`data/forecasts/forecast_log.csv`](data/forecasts/forecast_log.csv). Rows are only ever added, so the log is a dated public record. Only forecasts made before a film's release count.
3. **Looks for the actual opening.** After release it searches news headlines through the free [GDELT](https://www.gdeltproject.org/) news index. Any figure it finds is stored in [`data/forecasts/actuals.csv`](data/forecasts/actuals.csv) as `provisional`, until I check it and change it to `confirmed` (or `rejected`).
4. **Updates the dashboard.** It writes the dashboard's forecast table, `dashboard/forecasts.json`.

The dashboard also has **Forecast any film**: search for a title and the model runs in your browser. Searches go through a small relay ([`relay/`](relay/)) so the TMDB key stays private.

**A second finding: budgets appear late.** Before release, TMDB rarely lists a budget. On 5 December 2026 only 4 of 24 upcoming films had one, and *Avengers: Doomsday* did not. The main model learned from TMDB records as they look long after release. In those records a missing budget usually means a small film, so the model forecast *Avengers: Doomsday* at about US$15M. This is the same kind of hindsight problem as Part 2: the training data was filled in after the fact.

The fix is a twin model that never sees budget ([`src/train_nobudget.py`](src/train_nobudget.py)). It is used whenever TMDB lists no budget, and the dashboard marks those films. On the 2022 to 2024 test films it is a little less accurate than the main model:

| Test films, 2022 to 2024 | Main model | No-budget twin |
|---|---|---|
| MdAPE, all 487 films | 69.9% | 86.4% |
| MdAPE, 40 tentpoles | 38.8% | 41.9% |
| 80% interval contained the actual | 78.9% | 78.4% |

Forecasts are in 2025 US dollars, the model's unit. Films released after 2025 are not adjusted for inflation, as in training.

**Checks.** [`tests/check_forecaster.py`](tests/check_forecaster.py) confirms three things:
- The lightweight forecaster gives the same results as the trained LightGBM model, including US$189.6M for *Fire and Ash*.
- Features rebuilt from fresh TMDB records match the pipeline on the 487 test films: no input differs for more than one film (TMDB records edited since the download), and the median forecast gap is 0.00%.
- The browser copy agrees with the Python copy exactly.

[`tests/check_news.py`](tests/check_news.py) tests the headline reader on sample headlines.

## What I learned

1. **Write one forecast down and date it.** Four figures for one film are not a forecast.
2. **Pre-release data has a ceiling.** Budget and franchise history say "big film", not "big opening". Pre-sales, tracking surveys and reviews would be needed to see a fall in audience interest.
3. **Give a range, not a point.** The careful model's single figure was still twice too high. Its 80% interval did contain the result.

## Limitations

- **Coverage.** The targets file covers roughly the top 175 films a year.
- **Source not fully traced.** I could not identify the exact Kaggle page the targets file came from. The figures were checked for internal consistency (titles, years, IMDb ids, opening not above total gross) and spot-checked against Box Office Mojo, but not checked film by film.
- **Missing drivers.** Strong drivers of an opening are missing: screen count, marketing spend, reviews, pre-sales, tracking and competing releases.
- **TMDB data.** TMDB is a community database. Budgets are public estimates, and the metadata is a current snapshot that may have been edited after release.
- **Few very large films.** With 40 test tentpoles, the tentpole scores are noisy.
- **Pandemic gap.** Releases from March 2020 to December 2021 are excluded rather than modelled.
- **The actual figure.** It is the studio's reported weekend gross; final tallies may differ slightly.
- **The dashboard's what-if tool.** It shows how the final model responds to budget, release date, runtime, certificate, studio and the previous instalment's opening. It is not a causal estimate.

## Data, licences and what is not in this repository

- **Box-office figures.** Box Office Mojo's terms do not allow its data to be republished, so the full per-film figures are kept on my computer and not published here. Results, summary scores and charts are published. Individual figures shown on the dashboard are rounded to three significant figures and credited. The live forecaster needs past openings to judge sequels, directors and cast, so [`models/lookups.json`](models/lookups.json) holds them only as rounded logarithms (about 1% precision), keyed by TMDB id.
- **TMDB metadata.** TMDB's API terms (last updated 20 October 2023) do not allow redistributing its content and limit how long it may be stored. They also restrict using it to train machine-learning models. This is a non-commercial student project. The raw TMDB downloads and the processed film tables stay on my computer. What is published: the trained models as compact tree files (`models/forecaster*.json`), which the dashboard needs to forecast in the browser, and each forecast film's title and release date in the forecast log. If TMDB objects I will remove these and switch the features to [Wikidata](https://www.wikidata.org/) (CC0 licence). This product uses the TMDB API but is not endorsed or certified by TMDB.
- **News headlines for new actual openings.** Found through the [GDELT Project](https://www.gdeltproject.org/) DOC 2.0 API, which is free and asks to be cited and linked. Only headlines are read, and each figure links to its source article.
- **Prices.** US Bureau of Labor Statistics CPI-U via FRED, series [CPIAUCNS](https://fred.stlouisfed.org/series/CPIAUCNS).
- ***Avatar: Fire and Ash* actual opening.** [The Walt Disney Company, 22 December 2025](https://thewaltdisneycompany.com/news/avatar-fire-ash-opening-weekend/): US$89 million. [Variety](https://au.variety.com/2025/film/box-office/avatar-fire-and-ash-box-office-opening-weekend-james-cameron-31356) reported the Sunday estimate of US$88 million.

## How to run

**Just want to look?** Open `dashboard/index.html` in a browser, or read `notebook.ipynb`. Neither needs a key or any download.

**Want to see the pipeline run?** After steps 1 to 4 below, run `python -I sample/run_sample.py`. It needs no key and takes about a minute. It uses [420 made-up films](sample/boxoffice_targets_sample.csv) with random figures and writes only to `sample/output/`. The results mean nothing about real films; they show that the code runs and what the targets file should look like.

Re-running the real pipeline below needs a TMDB key and your own box-office targets file, because that file is not in this repository.

You need:
- Python 3.12;
- a free TMDB API key (create an account at themoviedb.org, then go to Settings, API);
- your own box-office targets file, saved in the project folder as `boxoffice_targets_template.csv`, with the columns `tmdb_id, title, release_year, opening_domestic, total_domestic, total_worldwide, imdb_id`.

1. Open a terminal in the project folder.
2. Create a virtual environment: `python -m venv .venv`
3. Activate it: on Windows `.venv\Scripts\activate`, on macOS or Linux `source .venv/bin/activate`
4. Install the packages: `pip install -r requirements.txt`
5. Set your key for this terminal: on Windows PowerShell `$env:TMDB_API_KEY = "your-key"`, on macOS or Linux `export TMDB_API_KEY=your-key`. On Windows the scripts also read a `TMDB_API_KEY` user environment variable. Never commit the key.
6. Run the pipeline in order:
   - `python -I src/fetch.py` downloads TMDB data and CPI into `data/raw/`. The first run makes about 6,000 rate-limited requests; later runs use the saved copies.
   - `python -I src/build.py` cleans the data and builds `data/processed/`.
   - `python -I src/train.py` tunes and tests the models, then saves the forecast to `models/`.
   - `python -I src/evaluate.py` compares the forecast with the actual opening, draws `charts/` and rebuilds the dashboard data (`src/dashboard.py`).
7. Open `notebook.ipynb` to read the analysis from top to bottom. Open `dashboard/index.html` in a browser for the dashboard.

`build.py`, `train.py` and `evaluate.py` use only the saved files, so the key is needed for the first download only.

For the live forecasts (Part 3), after the steps above:

8. `python -I src/train_nobudget.py` trains the no-budget twin and writes `models/forecaster_nobudget.json`.
9. `python -I src/lookups.py` writes the rounded past-opening table, `models/lookups.json`.
10. `python -I tests/check_forecaster.py` and `python -I tests/check_news.py` check that the lightweight forecaster and the headline reader work. The first also needs Node.js for the browser copy.
11. `python -I src/robot.py` forecasts the upcoming films and updates `dashboard/forecasts.json`. It needs only the Python standard library and the key. Add `--no-news` to skip the news search.

To follow a film the robot does not pick up, add a row to `data/forecasts/watchlist.csv` with its TMDB id (the number in its themoviedb.org address). To publish **Forecast any film**, set up the relay as described in [`relay/README.md`](relay/README.md).

## Repository layout

```
src/            pipeline scripts (common, fetch, build, train, evaluate, dashboard),
                live scripts (train_nobudget, lookups, forecaster, news, robot)
notebook.ipynb  the post-mortem analysis, start to finish
data/processed/ filter log (other processed files stay on the author's computer)
data/forecasts/ forecast log, actual openings found, watchlist
models/         results, summary scores, exported models, rounded lookups
charts/         PNG charts
dashboard/      dashboard page, browser forecaster, latest forecasts
relay/          key-hiding relay for "Forecast any film" (Cloudflare Worker)
sample/         made-up films for trying the pipeline without a key
tests/          checks for the forecaster and the headline reader
.github/        the weekly robot (GitHub Actions)
archive/        the original pre-release notebooks, unchanged since 16 December 2025
```

## Licence

Code: MIT. See [LICENSE](LICENSE). The data sources above keep their own terms.
