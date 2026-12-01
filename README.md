# NBA Predictions 🏀

A data analytics platform for NBA game predictions and DraftKings Pick 6 analysis. The React site runs on static hosting. The Streamlit app remains available as a reference during the migration.

## React site

Use Python 3.13 and Node.js 22 or newer. These commands build and preview the site from the cached data in this checkout.

```sh
python -m pip install -r requirements-site.txt
npm ci
npm run runtime:build
npm run data:build
npm run build
npm run preview
```

`npm run data:build -- --refresh` also requests current and missing data from the upstream providers. It keeps downloaded data in `.site-cache` for future builds. The regular build uses only the available caches, so an absent date, player, or season can show the page's original empty-data message.

The static site uses the React frontend shipped with Streamlit 1.61.1. The same frontend renders the navigation, toolbar, widgets, tables, and Plotly charts in both builds. A browser worker runs the original page scripts against the published snapshots. The snapshot exporter runs the Python models during the build, and Cloudflare Pages serves the finished files without a server process or a browser API key.

`python scripts/verify_static_ui.py` compares the production bundle with Streamlit in Chromium using the same data. Install Playwright and its Chromium browser to run the comparison.

### Cloudflare Pages

1. Create a **Direct Upload** Pages project. Add its name as the `CLOUDFLARE_PAGES_PROJECT` repository variable.
2. Add the `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` repository secrets. Grant the token Pages edit access for that account.
3. Run **Static NBA site on Cloudflare Pages** from GitHub Actions on the deployment branch. The workflow publishes `dist/`, refreshes the site every two hours on the default branch, and redeploys when the configured app or data files change on `main`.

Keep the project on its default SPA routing so bookmarked routes such as `/Game_Predictions` and `/Player_Stats` load on direct visits. The last deployed snapshot determines the freshness and coverage of odds, injuries, and stats. If a source times out, the build can reuse cached results. Snapshot generation uses the season configuration in `utils/data_fetcher.py`.

## Features

- **Game Predictions**: Win probabilities, predicted spreads & totals for every NBA game
- **Pick 6 Analysis**: Player prop modeling with over/under probabilities and entry building tools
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
| **App Framework** | Streamlit 1.61.1 React frontend on Cloudflare Pages |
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
