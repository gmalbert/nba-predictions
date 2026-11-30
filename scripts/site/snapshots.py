"""Resolve page data from the exported, same-origin snapshot files."""

from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pandas as pd

def configure(read_file, catalog):
    global read, inventory
    read = read_file
    inventory = {**catalog, "files": frozenset(catalog["files"])}
    load.cache_clear()


@lru_cache(maxsize=64)
def load(name):
    if name not in inventory["files"]:
        return None
    return json.loads(read(name))


def frame(name):
    data = load(name)
    return pd.DataFrame(**data) if data else pd.DataFrame()


def season_table(group):
    return lambda season: frame(f"{group}/{season}.json")


def get_today_predictions(game_date_mmddyyyy=None):
    day = (datetime.strptime(game_date_mmddyyyy, "%m/%d/%Y").date().isoformat()
           if game_date_mmddyyyy else today())
    return frame(f"games/{day}.json")


def today():
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def get_player_game_log_cached(player_id, season):
    return frame(f"players/{season}/{int(player_id)}.json")


def get_nbastuffer_teamstats(season, split="regular"):
    return frame(f"nbastuffer-teams/{season}/{split}.json")


def build_ref_lookup(season):
    return load(f"officials/{season}.json") or {}


def current_data(name, fallback):
    return (load(name) or fallback) if inventory["date"] == today() else fallback


def get_line_movement(home_team, away_team, date=None):
    df = frame(f"lines/{date or today()}.json")
    if df.empty:
        return df
    mask = (df["home_team"].str.contains(home_team, case=False, na=False)
            & df["away_team"].str.contains(away_team, case=False, na=False))
    if not mask.any():
        return pd.DataFrame()
    columns = ["fetched_at", "consensus_spread", "consensus_total", "best_home_ml", "best_away_ml"]
    result = df.loc[mask, columns].copy()
    result["fetched_at"] = pd.to_datetime(result["fetched_at"])
    return result.sort_values("fetched_at").reset_index(drop=True)


def total_key(home_id, away_id, line):
    return f"{int(home_id)}:{int(away_id)}:{float(line):.8f}" if line is not None else f"{int(home_id)}:{int(away_id)}"


def predict_total_points(home, away, model=None, consensus_line=None):
    default = {"predicted_total": None, "consensus_line": consensus_line, "direction": "—",
               "margin": None, "confidence": None}
    return (load("totals.json") or {}).get(total_key(home["TEAM_ID"], away["TEAM_ID"], consensus_line), default)


def modules():
    data = ModuleType("utils.data_fetcher")
    exports = {
        "CURRENT_SEASON": inventory["currentSeason"],
        "HISTORICAL_SEASONS": inventory["seasons"],
        "BOOK_LABELS": inventory["bookLabels"],
        "SBRSCRAPE_BOOKS": inventory["sportsbooks"],
        "get_all_teams": lambda: frame("teams.json"),
        "get_all_active_players": lambda: frame("active-players.json"),
        "get_today_predictions": get_today_predictions,
        "get_league_game_log_cached": season_table("team-logs"),
        "get_league_team_stats_cached": season_table("team-stats"),
        "get_league_player_stats_cached": season_table("player-stats"),
        "get_team_estimated_metrics_cached": season_table("team-metrics"),
        "get_standings": season_table("standings"),
        "get_player_game_log_cached": get_player_game_log_cached,
        "get_nbastuffer_teamstats": get_nbastuffer_teamstats,
        "get_nbastuffer_playerstats": season_table("nbastuffer-players"),
        "get_nbastuffer_refstats": season_table("nbastuffer-officials"),
        "get_today_referee_assignments": lambda: frame("referees.json") if inventory["date"] == today() else pd.DataFrame(),
        "get_injury_report": lambda: frame("injuries.json") if inventory["date"] == today() else pd.DataFrame(),
        "get_multi_book_odds": lambda: current_data("odds.json", []),
        "get_databallr_teams": lambda: frame("databallr.json"),
        "get_line_movement": get_line_movement,
        "build_ref_lookup": build_ref_lookup,
    }
    data.__dict__.update(exports)

    models = ModuleType("utils.model_utils")
    models.MODEL_DIR = Path("/model-artifacts")
    models.EloSystem = None
    models.load_models = dict
    models.load_eval_metrics = lambda: load("eval-metrics.json") or {}
    models.load_totals_model = lambda: True if "totals.json" in inventory["files"] else None

    predictions = ModuleType("utils.prediction_engine")
    predictions.predict_total_points = predict_total_points
    predictions.predict_today_games = get_today_predictions
    return data, models, predictions
