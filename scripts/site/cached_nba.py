"""Create preview snapshots from the season data already checked into Git."""

import pandas as pd


def team_results(log, teams):
    if log.empty:
        return log
    names = teams.set_index("id")["full_name"]
    return log.assign(TEAM_NAME=log["TEAM_ID"].map(names))


def team_statistics(log):
    if log.empty:
        return log
    counts = ["PTS", "FGM", "FGA", "FTM", "FTA", "AST", "STL", "BLK", "TOV", "FG3M",
              "FG3A", "OREB", "DREB", "REB", "PLUS_MINUS"]
    opponent_stats = ["PTS", "FGM", "FGA"]
    opponent = log[["GAME_ID", "TEAM_ID", *opponent_stats]].add_prefix("OPP_")
    games = log.merge(opponent, left_on="GAME_ID", right_on="OPP_GAME_ID")
    games = games.loc[games["TEAM_ID"].ne(games["OPP_TEAM_ID"])].copy()
    games["W"] = games["WL"].eq("W")
    grouped = games.groupby(["TEAM_ID", "TEAM_NAME"])
    averages = grouped[[*counts, *(f"OPP_{stat}" for stat in opponent_stats)]].mean()
    for label, made, attempted in (
        ("FG_PCT", "FGM", "FGA"), ("FG3_PCT", "FG3M", "FG3A"), ("OPP_FG_PCT", "OPP_FGM", "OPP_FGA"),
    ):
        averages[label] = averages[made].div(averages[attempted].replace(0, float("nan")))
    averages["GP"] = grouped.size()
    averages["W"] = grouped["W"].sum()
    averages["L"] = averages["GP"] - averages["W"]
    averages["W_PCT"] = averages["W"] / averages["GP"]
    return averages.reset_index()


def rating_team_key(team, keys):
    nickname = team["nickname"]
    market = team["full_name"].removesuffix(nickname).strip()
    return next((name for name in (market, team["city"], f"LA {nickname}") if name in keys), None)


def advanced_ratings(team_ratings, teams):
    if team_ratings.empty:
        return team_ratings
    columns = {"oEFF": "E_OFF_RATING", "dEFF": "E_DEF_RATING", "eDIFF": "E_NET_RATING", "PACE": "E_PACE"}
    team_ratings = team_ratings.drop_duplicates("TEAM")
    keys = set(team_ratings["TEAM"])
    names = teams.assign(TEAM=teams.apply(lambda team: rating_team_key(team, keys), axis=1))
    ratings = names[["TEAM", "id", "full_name"]].merge(team_ratings[["TEAM", *columns]], on="TEAM")
    ratings = ratings.drop(columns="TEAM").rename(columns={"id": "TEAM_ID", "full_name": "TEAM_NAME", **columns})
    for name in columns.values():
        ratings[name] = pd.to_numeric(ratings[name], errors="coerce")
    return ratings


def standings_from_results(log, teams, team_ratings):
    if log.empty or team_ratings.empty:
        return pd.DataFrame()
    alignment = team_ratings.drop_duplicates("TEAM").set_index("TEAM")[["CONF", "DIVISION"]].to_dict("index")
    team_info = teams.set_index("id").to_dict("index")
    rows = []
    for team_id, games in log.sort_values(["GAME_DATE", "GAME_ID"]).groupby("TEAM_ID"):
        team = team_info[team_id]
        location = alignment.get(rating_team_key(team, alignment))
        if location is None:
            continue
        wins = games["WL"].eq("W")
        home = games["MATCHUP"].str.contains("vs.", regex=False)
        last = games["WL"].iloc[-1]
        streak = games["WL"].iloc[::-1].eq(last).cummin().sum()

        def record(results):
            return f"{int(results.sum())}-{int((~results).sum())}"

        rows.append({"TeamCity": team["city"], "TeamName": team["nickname"], "Conference": location["CONF"],
                     "Division": location["DIVISION"], "WINS": wins.sum(), "LOSSES": (~wins).sum(),
                     "WinPCT": wins.mean(), "HOME": record(wins[home]), "ROAD": record(wins[~home]),
                     "L10": record(wins.tail(10)), "strCurrentStreak": f"{last} {streak}"})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(["WinPCT", "WINS", "TeamCity", "TeamName"], ascending=[False, False, True, True])
    frame["Rank"] = frame.groupby("Conference")["WinPCT"].rank(method="min", ascending=False).astype(int)
    for group, column in (("Conference", "ConferenceGamesBack"), ("Division", "DivisionGamesBack")):
        leader = frame.groupby(group)[["WINS", "LOSSES"]].transform("first")
        frame[column] = (leader["WINS"] - frame["WINS"] + frame["LOSSES"] - leader["LOSSES"]) / 2
    return frame


def odds_for_date(frame, day):
    if frame.empty:
        return []
    games = frame.loc[frame["date"].astype(str).str[:10].eq(day)].drop_duplicates(
        ["home_team", "away_team"], keep="last",
    )
    markets = [("ml_home_", "home_ml"), ("ml_away_", "away_ml"), ("spread_", "home_spread"),
               ("total_", "total"), ("over_odds_", "over_odds"), ("under_odds_", "under_odds")]
    return [
        {"home_team": row["home_team"], "away_team": row["away_team"], **{
            name: {key.removeprefix(prefix): float(value) for key, value in row.items()
                   if key.startswith(prefix) and pd.notna(value)}
            for prefix, name in markets
        }}
        for row in games.to_dict("records")
    ]
