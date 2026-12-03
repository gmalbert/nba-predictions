"""Build the public data and default page renders for the static React site."""

import argparse
import ast
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/site")]

from utils import data_fetcher as nba, feature_engine, model_utils, prediction_engine
from nba_api.stats.endpoints import leaguegamelog, scheduleleaguev2
import cached_nba
import ui


DAY = datetime.now(ZoneInfo("America/New_York")).date()
SEASON = nba.CURRENT_SEASON
SEASONS = list(dict.fromkeys([*nba.HISTORICAL_SEASONS, SEASON]))
HISTORY = ROOT / nba.HIST_DIR
MODEL_CHOICES = ["Ensemble", "XGBoost", "LightGBM", "Logistic Regression", "Random Forest"]
OUTPUT = ROOT / "public/data"
ASSET_LIMIT = 25 * 1024 * 1024


def write(name, data):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > ASSET_LIMIT:
        raise ValueError(f"Static file exceeds the Cloudflare Pages limit: {name}")
    path.write_text(payload, encoding="utf-8")


def save_frame(name, df):
    if df is not None and not df.empty:
        write(name, json.loads(df.to_json(orient="split", date_format="iso", double_precision=15)))


def read_parquet(path):
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame()


def attempt(name, call, fallback):
    try:
        return call()
    except Exception as exc:
        print(f"{name} unavailable ({type(exc).__name__})", file=sys.stderr)
        return fallback


def season_cache(path, getter, refresh):
    previous = read_parquet(path)
    if not refresh:
        return previous
    # The shared fetch functions use an on-disk cache. Preserve that cache
    # until the replacement has been fetched and written successfully.
    backup = path.with_suffix(".previous")
    if path.exists():
        path.replace(backup)
    try:
        result = attempt(path.stem, getter, pd.DataFrame())
        return result if not result.empty else previous
    finally:
        if backup.exists():
            if path.exists():
                backup.unlink()
            else:
                backup.replace(path)


def load_league_player_logs(season, refresh):
    path = HISTORY / f"league_players_gamelog_{season}.parquet"

    def fetch():
        nba._sleep()
        frame = leaguegamelog.LeagueGameLog(
            season=season, season_type_all_star="Regular Season", player_or_team_abbreviation="P", timeout=20,
        ).get_data_frames()[0]
        if not frame.empty:
            frame.to_parquet(path, index=False)
        return frame

    return season_cache(path, fetch, refresh)


def export_seasons(refresh, active_ids, teams, provenance):
    team_logs = {}
    for season in SEASONS:
        print(f"Exporting {season} stats", flush=True)
        tag = season.replace("-", "_")
        ratings = nba.get_nbastuffer_teamstats(season)
        sources = [
            ("team-logs", f"league_gamelog_{tag}_Regular_Season", nba.get_league_game_log),
            ("team-stats", f"league_teamstats_{tag}_Regular_Season", nba.get_league_team_stats),
            ("player-stats", f"league_playerstats_{tag}_Regular_Season", nba.get_league_player_stats),
            ("team-metrics", f"team_est_metrics_{tag}", nba.get_team_estimated_metrics),
        ]
        for group, stem, fetch in sources:
            path = HISTORY / f"{stem}.parquet"
            frame = season_cache(path, lambda: fetch(season), refresh and (season == SEASON or not path.exists()))
            asset = f"{group}/{season}.json"
            if group == "team-logs":
                if frame.empty:
                    frame = read_parquet(HISTORY / f"espn_gamelog_{tag}.parquet")
                if not frame.empty and frame["GAME_ID"].astype(str).str.startswith("espn:").all():
                    frame = cached_nba.team_results(frame, teams)
                    provenance[asset] = "ESPN cached box scores"
            if frame.empty and group == "team-stats" and f"team-logs/{season}.json" in provenance:
                frame = cached_nba.team_statistics(team_logs[season])
                if not frame.empty:
                    provenance[asset] = "Calculated from cached ESPN box scores"
            if frame.empty and group == "team-metrics":
                frame = cached_nba.advanced_ratings(ratings, teams)
                if not frame.empty:
                    provenance[asset] = "Cached nbastuffer efficiency ratings"
            save_frame(asset, frame)
            if group == "team-logs":
                team_logs[season] = frame

        path = HISTORY / f"standings_{tag}.parquet"
        standings = (nba.get_standings(season) if refresh and (season == SEASON or not path.exists())
                     else read_parquet(path).drop(columns=["FETCH_DATE"], errors="ignore"))
        asset = f"standings/{season}.json"
        if standings.empty and f"team-logs/{season}.json" in provenance:
            standings = cached_nba.standings_from_results(team_logs[season], teams, ratings)
            if not standings.empty:
                provenance[asset] = "Calculated from cached ESPN results, with conference and division assignments from nbastuffer"
        save_frame(asset, standings)
        save_frame(f"nbastuffer-players/{season}.json", nba.get_nbastuffer_playerstats(season))
        save_frame(f"nbastuffer-officials/{season}.json", nba.get_nbastuffer_refstats(season))
        officials = nba.build_ref_lookup(season)
        write(f"officials/{season}.json", json.loads(pd.DataFrame(officials).to_json()))
        save_frame(f"nbastuffer-teams/{season}/regular.json", ratings)
        for split in ("home", "road", "last5"):
            save_frame(f"nbastuffer-teams/{season}/{split}.json", nba.get_nbastuffer_teamstats(season, split))

        players_path = HISTORY / f"league_players_gamelog_{season}.parquet"
        logs = load_league_player_logs(season, refresh and (season == SEASON or not players_path.exists()))
        if not logs.empty:
            logs = logs.loc[logs["PLAYER_ID"].isin(active_ids)].rename(columns={"GAME_ID": "Game_ID"})
            for player_id, player_games in logs.groupby("PLAYER_ID"):
                games = player_games.sort_values("GAME_DATE", ascending=False)
                save_frame(f"players/{season}/{int(player_id)}.json", games.reset_index(drop=True))
        for path in HISTORY.glob(f"playerlog_*_{tag}.parquet"):
            player_id = path.stem.split("_")[1]
            name = f"players/{season}/{player_id}.json"
            if not (OUTPUT / name).exists():
                save_frame(name, read_parquet(path))
    return team_logs


def historical_schedule(team_logs):
    frames = [frame for frame in team_logs.values() if not frame.empty]
    frames += [read_parquet(path) for path in HISTORY.glob("league_gamelog_*_Playoffs.parquet")]
    if not frames:
        return pd.DataFrame()
    games = pd.concat(frames)
    home = games[games["MATCHUP"].str.contains("vs.", regex=False, na=False)]
    away = games[games["MATCHUP"].str.contains("@", regex=False, na=False)]
    columns = ["GAME_ID", "TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION"]
    joined = home[[*columns, "GAME_DATE"]].drop_duplicates("GAME_ID").merge(
        away[columns].drop_duplicates("GAME_ID"), on="GAME_ID", suffixes=("_home", "_away"),
    )
    labels = {f"{column}_{side}": f"{prefix}_{column}" for column in columns[1:]
              for side, prefix in (("home", "HOME"), ("away", "VISITOR"))}
    return joined.rename(columns=labels)


def published_schedule():
    url = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"
    response = requests.get(url, headers={"Referer": "https://www.nba.com/"}, timeout=20)
    response.raise_for_status()
    games = []
    for date in response.json()["leagueSchedule"]["gameDates"]:
        for game in date["games"]:
            day = game.get("gameDateEst", "")[:10]
            if not day or not game["homeTeam"]["teamId"] or not game["awayTeam"]["teamId"]:
                continue
            row = {"GAME_ID": game["gameId"], "GAME_DATE": day}
            for source, label in (("homeTeam", "HOME"), ("awayTeam", "VISITOR")):
                team = game[source]
                row[f"{label}_TEAM_ID"] = team["teamId"]
                row[f"{label}_TEAM_NAME"] = f"{team['teamCity']} {team['teamName']}"
                row[f"{label}_TEAM_ABBREVIATION"] = team["teamTricode"]
            games.append(row)
    return pd.DataFrame(games)


def stats_schedule():
    start = DAY.year if DAY.month >= 10 else DAY.year - 1
    season = f"{start}-{(start + 1) % 100:02}"
    schedule = scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=20).season_games.get_data_frame()
    rows = pd.DataFrame({
        "GAME_ID": schedule["gameId"],
        "GAME_DATE": pd.to_datetime(schedule["gameDateEst"], errors="coerce").dt.strftime("%Y-%m-%d"),
    })
    for source, label in (("homeTeam", "HOME"), ("awayTeam", "VISITOR")):
        rows[f"{label}_TEAM_ID"] = schedule[f"{source}_teamId"]
        rows[f"{label}_TEAM_NAME"] = schedule[f"{source}_teamCity"] + " " + schedule[f"{source}_teamName"]
        rows[f"{label}_TEAM_ABBREVIATION"] = schedule[f"{source}_teamTricode"]
    return rows.dropna(subset=["GAME_DATE"]).loc[lambda frame: frame["HOME_TEAM_ID"].gt(0) & frame["VISITOR_TEAM_ID"].gt(0)]


def export_games(team_logs, refresh, *, score_schedule=True):
    schedule = historical_schedule(team_logs) if score_schedule else pd.DataFrame()
    schedule_path = HISTORY / "static_schedule_latest.parquet"
    upcoming = read_parquet(schedule_path)
    if refresh:
        updated = attempt("NBA schedule endpoint", stats_schedule, pd.DataFrame())
        if updated.empty:
            updated = attempt("NBA published schedule", published_schedule, pd.DataFrame())
        if not updated.empty:
            upcoming = updated
            upcoming.to_parquet(schedule_path, index=False)
        header, _ = nba.get_today_scoreboard(DAY.strftime("%m/%d/%Y"))
        if not header.empty:
            upcoming = pd.concat([upcoming, header.assign(GAME_DATE=DAY.isoformat())], ignore_index=True)
    if score_schedule and not upcoming.empty:
        schedule = pd.concat([schedule, upcoming]).drop_duplicates("GAME_ID", keep="last")

    predictions_by_day = {}
    current_games = team_logs.get(SEASON, pd.DataFrame())
    if not schedule.empty and not current_games.empty:
        pair = ["HOME_TEAM_ID", "VISITOR_TEAM_ID"]
        # The legacy predictor uses the same current-season features for a
        # matchup on any selected date. Score each ordered pair once.
        distinct = schedule.drop_duplicates(pair)
        with patch.object(prediction_engine, "get_today_scoreboard", return_value=(distinct, pd.DataFrame())), \
             patch.object(prediction_engine, "get_league_game_log_cached", return_value=current_games):
            predicted = prediction_engine.predict_today_games()
        if not predicted.empty:
            values = predicted.drop(columns=["game_id", "home_team", "away_team"])
            populated = schedule.merge(values, left_on=pair, right_on=["home_team_id", "away_team_id"])
            populated = populated.rename(columns={"GAME_ID": "game_id", "HOME_TEAM_NAME": "home_team",
                                                  "VISITOR_TEAM_NAME": "away_team"})
            populated["GAME_DATE"] = pd.to_datetime(populated["GAME_DATE"], format="mixed").dt.date
            populated = populated.drop_duplicates(["GAME_DATE", *pair], keep="last")
            for day, games in populated.groupby("GAME_DATE"):
                predictions_by_day[str(day)] = games[predicted.columns].reset_index(drop=True)

    # A persisted prediction is the first result returned by the Streamlit app.
    for path in HISTORY.glob("predictions_????-??-??.parquet"):
        cached = read_parquet(path)
        if not cached.empty:
            predictions_by_day[path.stem.removeprefix("predictions_")] = cached
    for day, games in predictions_by_day.items():
        save_frame(f"games/{day}.json", games)
    return predictions_by_day


def export_totals(current_games, game_dates, odds):
    model = model_utils.load_totals_model()
    if model is None or current_games.empty or not game_dates:
        return
    teams = {}
    for team, log in current_games.groupby("TEAM_ID"):
        features = feature_engine.engineer_team_features(log.sort_values("GAME_DATE"))
        if not features.empty:
            teams[int(team)] = features.sort_values("GAME_DATE").iloc[-1]
    games = pd.concat(game_dates.values()).drop_duplicates(["home_team_id", "away_team_id"])
    book_lookup = {g["home_team"].split()[-1].lower(): g for g in odds if g.get("home_team")}
    totals = {}
    for game in games.itertuples():
        home, away = teams.get(game.home_team_id), teams.get(game.away_team_id)
        if home is None or away is None:
            continue
        offers = book_lookup.get(game.home_team.split()[-1].lower(), {}).get("total") or {}
        values = [value for value in offers.values() if value is not None]
        lines = [None] + ([sum(values) / len(values)] if values else [])
        for line in lines:
            matchup = f"{int(game.home_team_id)}:{int(game.away_team_id)}"
            key = matchup if line is None else f"{matchup}:{float(line):.8f}"
            totals[key] = prediction_engine.predict_total_points(home, away, model, line)
    write("totals.json", totals)


def export_model_renders():
    path = ROOT / "pages/6_Model_Performance.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    feature_start = next(i for i, statement in enumerate(source.body) if "🔬 Feature Importance" in ast.unparse(statement))
    feature_end = next(i for i, statement in enumerate(source.body) if "🕐 Season-by-Season Backtest" in ast.unparse(statement))
    feature_code = compile(ast.Module(body=source.body[feature_start:feature_end], type_ignores=[]), str(path), "exec")
    seen = {}
    predict = model_utils.ensemble_predict_proba

    def cached_probs(models, matrix):
        key = tuple(pd.util.hash_pandas_object(matrix, index=False).values)
        if key not in seen:
            seen[key] = predict(models, matrix)
        return seen[key]

    with patch.dict(sys.modules, {"streamlit": ui}), \
         patch.object(model_utils, "load_models", cache(model_utils.load_models)), \
         patch.object(model_utils, "ensemble_predict_proba", cached_probs), \
         patch.object(feature_engine, "get_training_dataset", cache(feature_engine.get_training_dataset)):
        for season in SEASONS:
            print(f"Rendering model evaluation for {season}", flush=True)
            ui.reset({"Evaluation Season": season})
            namespace = runpy.run_path(str(path))
            result = ui.result()
            start = next(i for i, node in enumerate(result["main"]) if node.get("text") == "🔬 Feature Importance")
            end = next(i for i, node in enumerate(result["main"]) if node.get("text") == "🕐 Season-by-Season Backtest")
            base = {"main": result["main"][:start] + result["main"][end:], "insertAt": start}
            write(f"model/{season}/base.json", base)
            write(f"model/{season}/0.json", result["main"][start:end])
            for index, model in enumerate(MODEL_CHOICES[1:], start=1):
                ui.reset()
                namespace["model_choice"] = model
                exec(feature_code, namespace)
                write(f"model/{season}/{index}.json", ui.result()["main"])


def export_prop_distributions(season, asset):
    """Publish the parameters used to score custom Pick 6 lines in React."""
    models = {}
    stat_columns = feature_engine.PROP_STAT_MAP
    for path in (OUTPUT / "players" / season).glob("*.json"):
        game_log = pd.DataFrame(**json.loads(path.read_text(encoding="utf-8")))
        if game_log.empty:
            continue
        features = feature_engine.engineer_player_features(game_log).sort_values("GAME_DATE")
        distributions = {}
        for stat, column in stat_columns.items():
            if column not in features:
                continue
            values = features[column].dropna().to_numpy()
            if len(values):
                mean, std = prediction_engine.player_prop_distribution(values)
                distributions[stat] = {"mean": mean, "std": std}
        if distributions:
            models[path.stem] = distributions
    write(asset, models)


def main(refresh):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teams = nba.get_all_teams()
    players = nba.get_all_active_players()
    save_frame("teams.json", teams)
    save_frame("active-players.json", players)
    sources = {}
    team_logs = export_seasons(refresh, set(players["id"]), teams, sources)
    odds_path = HISTORY / f"sportsbook-{DAY}.json"
    odds = json.loads(odds_path.read_text(encoding="utf-8")) if odds_path.exists() else []
    if refresh:
        source_get = requests.get

        def odds_get(url, **kwargs):
            kwargs.setdefault("timeout", 15)
            return source_get(url, **kwargs)

        with patch.object(requests, "get", odds_get):
            updated_odds = nba.get_multi_book_odds()
        if updated_odds:
            odds = updated_odds
            odds_path.write_text(json.dumps(odds), encoding="utf-8")
            nba.snapshot_odds(odds)
    if not odds:
        odds = cached_nba.odds_for_date(read_parquet(HISTORY / f"odds_{SEASON.replace('-', '_')}.parquet"), DAY.isoformat())
        if odds:
            sources["odds.json"] = "Cached sportsbook odds"
    write("odds.json", odds)
    lines = read_parquet(ROOT / nba.ODDS_SNAPSHOTS_PATH)
    if not lines.empty:
        for date, frame in lines.groupby("date"):
            save_frame(f"lines/{str(date)[:10]}.json", frame)
    injuries = nba.get_injury_report() if refresh else read_parquet(ROOT / nba.INJURY_CACHE_PATH)
    if refresh and not injuries.empty:
        injuries.to_parquet(nba.INJURY_CACHE_PATH, index=False)
    save_frame("injuries.json", injuries)
    save_frame("referees.json", nba.get_today_referee_assignments())
    save_frame("databallr.json", nba.get_databallr_teams())
    write("eval-metrics.json", model_utils.load_eval_metrics())
    games = export_games(team_logs, refresh, score_schedule=refresh or f"team-logs/{SEASON}.json" not in sources)
    export_totals(team_logs[SEASON], games, odds)
    export_model_renders()
    export_prop_distributions(SEASON, "prop-distributions.json")
    archived = next((season for season in reversed(SEASONS) if season != SEASON and
                     (OUTPUT / "players" / season).is_dir()), None)
    if archived:
        export_prop_distributions(archived, f"prop-distributions/{archived}.json")
    catalog = {
        "date": DAY.isoformat(), "generatedAt": datetime.now(timezone.utc).isoformat(),
        "seasons": list(SEASONS), "currentSeason": SEASON, "models": MODEL_CHOICES,
        "bookLabels": nba.BOOK_LABELS, "sportsbooks": list(nba.SBRSCRAPE_BOOKS),
        "sources": sources,
        "files": sorted(path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob("*.json")),
    }
    revision = ROOT / ".cloudflare-snapshot-revision"
    if revision.is_file():
        catalog["refreshRequestedAt"] = revision.read_text(encoding="utf-8").strip()
    write("catalog.json", catalog)


def isolated_data_cache():
    global HISTORY
    cache_path = ROOT / ".site-cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    manifest = cache_path / "seeds.json"
    old_hashes = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    hashes = {}
    for source in (HISTORY, ROOT / "data_files"):
        target = cache_path / "historical" if source == HISTORY else cache_path
        target.mkdir(parents=True, exist_ok=True)
        for file in source.glob("*.parquet"):
            cached = target / file.name
            with file.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            relative = file.relative_to(ROOT).as_posix()
            hashes[relative] = digest
            if not cached.exists() or old_hashes.get(relative) != digest:
                if cached.exists() and file.name == "odds_snapshots.parquet":
                    merged = pd.concat([read_parquet(cached), read_parquet(file)]).drop_duplicates()
                    merged.to_parquet(cached, index=False)
                    continue
                shutil.copyfile(file, cached)
    manifest.write_text(json.dumps(hashes), encoding="utf-8")
    HISTORY = nba.HIST_DIR = cache_path / "historical"
    nba.ODDS_SNAPSHOTS_PATH = cache_path / "odds_snapshots.parquet"
    nba.INJURY_CACHE_PATH = HISTORY / "injury_report_latest.parquet"


def build(refresh):
    global OUTPUT
    isolated_data_cache()
    destination = OUTPUT
    with TemporaryDirectory(dir=ROOT / ".site-cache") as tmp:
        OUTPUT = Path(tmp) / "data"
        try:
            main(refresh)
            catalog_file = destination / "catalog.json"
            previous = json.loads(catalog_file.read_text(encoding="utf-8"))["files"] if catalog_file.exists() else []
            staged = OUTPUT / "catalog.json"
            current = set(json.loads(staged.read_text(encoding="utf-8"))["files"])
            for source in OUTPUT.rglob("*"):
                if not source.is_file() or source == staged:
                    continue
                target = destination / source.relative_to(OUTPUT)
                target.parent.mkdir(parents=True, exist_ok=True)
                replace_asset(source, target)
            replace_asset(staged, catalog_file)
            for name in set(previous) - current:
                obsolete = (destination / name).resolve()
                if obsolete.is_relative_to(destination) and obsolete.suffix == ".json":
                    obsolete.unlink(missing_ok=True)
        finally:
            OUTPUT = destination


def replace_asset(source, target):
    for retry in range(6):
        try:
            source.replace(target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or retry == 5:
                raise
            # A local preview can briefly hold an open read handle on Windows.
            sleep(0.05 * 2 ** retry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="fetch missing historical data and refresh current feeds")
    options = parser.parse_args()
    build(options.refresh)
