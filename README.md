# NBA Predictions 🏀

A data analytics platform for NBA game predictions and DraftKings Pick 6 analysis. The React site runs on static hosting. The Streamlit app remains available as a reference during the migration.

## React site

Use Python 3.13 and Node.js 22 or newer. These commands build and preview the site from the cached data in this checkout.

```sh
python -m pip install -r requirements-site.txt
npm ci
npm run data:build
npm run build
npm run preview
```

`npm run data:build -- --refresh` also requests current and missing data from the upstream providers. It keeps downloaded data in `.site-cache` for future builds. The regular build publishes checked-in predictions and uses cached ESPN box scores and nbastuffer ratings when league feeds are missing. The player pages select an available season when current game logs are missing and label the displayed season.

The interface is built with React and Vite. Cloudflare Pages serves the app and its data snapshots. Python runs during the snapshot build to generate game predictions, totals, player prop model parameters, and model evaluation reports. The browser requests the snapshots needed for the current page and loads Plotly when a chart approaches the viewport. The legacy Streamlit app remains available for reference with `streamlit run predictions.py`.

`npm run verify:ui` checks the production bundle in Chromium, including deep links, page controls, and asset requests. Run `npx playwright install chromium` to install the test browser.

### Cloudflare Pages

1. Connect a Cloudflare Pages project to the GitHub repository with `main` as its production branch and `dist` as its output directory. Set `SKIP_DEPENDENCY_INSTALL=true`, `PYTHON_VERSION=3.13.3`, `NODE_VERSION=22`, `OMP_NUM_THREADS=2`, and `OPENBLAS_NUM_THREADS=2` in its production build environment.
2. Set the build command to `npm run build:pages`. This installs the Python and Node dependencies, refreshes the data snapshots, and builds `dist`.
3. Create a Pages deploy hook for `main` and store its URL in the GitHub Actions secret `CLOUDFLARE_PAGES_DEPLOY_HOOK`. Set `CLOUDFLARE_PAGES_URL` to the production URL. Use the workflow to trigger production builds and disable automatic branch deployments in the Pages project to avoid duplicate builds.
4. **Static NBA site on Cloudflare Pages** requests and verifies a deployment every two hours from October 15 through June 30, after the nightly NBA pipeline succeeds, and when the site source changes on `main`. It can also run on demand from `main`.

Keep the project on its default SPA routing so bookmarked routes such as `/Game_Predictions` and `/Player_Stats` load on direct visits. The last deployed snapshot determines the freshness and coverage of odds, injuries, and stats. If a source times out, the build can reuse cached results. Snapshot generation uses the rolling NBA season in `utils/data_fetcher.py`. NBA and hoopR ingest runs daily in season. Referee assignments refresh after their published release time, and odds are collected every 30 minutes during game hours through the playoffs.

## Features

- **Game Predictions**: Win probabilities, predicted spreads & totals for every NBA game
- **Pick 6 Analysis**: Player prop modeling, custom line comparisons, and player leaderboards
- **Team Stats**: Interactive team dashboards with rolling averages, rankings, and comparisons
- **Player Stats**: Individual player analysis, game logs, splits, and trend charts
- **Model Performance**: Accuracy tracking, calibration plots, and backtesting results
- **hoopR Feature Enrichment**: Team and PBP-derived stats are pre-cached and used to improve model predictions.
## Data Sources

- [**nba_api**](https://github.com/swar/nba_api) — Primary data source for game data, box scores, player stats, and league standings
- **sportsdataverse hoopR** — Team box and play-by-play derived features used for model enrichment
- **Basketball Reference** — Advanced metrics, four factors, and historical data
- **The Odds API** — Market odds for model calibration and edge detection
- **ESPN / Rotowire** — Injury reports and lineup confirmations

## Tech Stack

| Category | Tools |
|----------|-------|
| **App Framework** | React and Vite on Cloudflare Pages |
| **Data** | nba_api, BeautifulSoup4, requests |
| **Analysis** | pandas, NumPy, SciPy, statsmodels |
| **ML Models** | scikit-learn, XGBoost, LightGBM |
| **Visualization** | Plotly, Matplotlib, Seaborn |

## Roadmap

See the [docs/](docs/) folder for detailed planning:

- [Data Sources](docs/data_sources.md) — nba_api endpoints, scraping targets, odds APIs
- [Features](docs/features.md) — Team, player, matchup, and Pick 6 feature engineering
- [Layout](docs/layout.md) — Streamlit page structure and UI design
- [Models](docs/models.md) — ML model selection, training, and evaluation
- [Predictions](docs/predictions.md) — Game outcome and Pick 6 prediction methodology

## Latest updates (2026-03-24)

- Referee assignments now use `nba_official` as primary source with ESPN fallback; eliminated duplicates (e.g. J.T. Orr / JT Orr mismatch), and dropped `ESPN_GAME_ID` from schema.
- Added workflow `.github/workflows/referee-assignments.yml` scheduled at `0 16 * * *` (11 AM ET) and manual `workflow_dispatch`.
- Implemented `scripts/preload_cache.py` to prewarm parquet cache + run predictions; integrated into `.github/workflows/nightly-pipeline.yml`.
- Added `get_today_predictions()` and `run_and_cache_predictions()` in `utils/data_fetcher.py`.
- Added disk cache for `get_standings()` with same-day freshness guard in `utils/data_fetcher.py`.
- Added hoopR integration with pre-cached team box and PBP-derived features via `utils/hoopr_fetcher.py` and `scripts/fetch_hoopr_data.py`.
- Added new daily workflow `.github/workflows/hoopr-daily.yml` to refresh hoopR data and commit updated parquet caches.
- Added `refresh_hoopr_data()` to `scripts/preload_cache.py` so nightly cache warming includes hoopR features.
- Fixed injury report team field parsing in `get_injury_report()` (`team_entry.displayName` instead of nested `team.displayName`).
- Moved injury report section to top-level in `pages/1_Game_Predictions.py` so it renders independent of prediction success.
- Verified and corrected column mapping in Streamlit UI:
  - `pages/3_Team_Stats.py`: standings columns `HOME`, `ROAD`, `L10`, `strCurrentStreak` (real API fields), plus humanized labels.
  - `pages/4_Player_Stats.py`: renamed game log columns with confirmed fields (`GAME_DATE`, `MATCHUP`, `WL`, `FG_PCT`, etc.).
  - `pages/1_Game_Predictions.py`: injury report title-case columns and include team correctly.
- Added a robust data verification process to inspect actual parquet schema before renaming columns (avoid assumptions).
