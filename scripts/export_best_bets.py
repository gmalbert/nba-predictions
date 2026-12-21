"""
scripts/export_best_bets.py — NBA (nba-predictions)
Reads the pre-computed predictions parquet (written by scripts/preload_cache.py)
and joins current, timestamped The Odds API moneylines by teams and tip time.
Writes data_files/best_bets_today.json in the unified Sports Picks Grid schema.
"""
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

SPORT = "NBA"
MODEL_VERSION = "1.0.0"
_ET = ZoneInfo("America/New_York")
OUT_PATH = Path("data_files/best_bets_today.json")
ODDS_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
BOOK = "draftkings"
MAX_QUOTE_AGE = timedelta(hours=2)
TIP_TOLERANCE = timedelta(minutes=10)


@dataclass(frozen=True)
class MoneylineQuote:
    provider_event_id: str
    home: str
    away: str
    tip: datetime
    updated: datetime
    observed: datetime
    home_price: float
    away_price: float


def _write(
    bets: list,
    notes: str = "",
    *,
    status: str | None = None,
    research_forecasts: list | None = None,
    withheld_count: int = 0,
    quote_feed_status: str = "not_requested",
) -> None:
    research_forecasts = research_forecasts or []
    today = datetime.now(tz=_ET).date()
    start_year = today.year if today.month >= 10 else today.year - 1
    payload: dict = {
        "meta": {
            "sport": SPORT,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_version": MODEL_VERSION,
            "season": f"{start_year}-{str(start_year + 1)[-2:]}",
            "slate_date": today.isoformat(),
            "quote_feed_status": quote_feed_status,
            "status": status or ("ok" if bets else "no_picks"),
            "tier_definition": "edge-v1",
            "research_forecast_count": len(research_forecasts),
            "withheld_event_count": withheld_count,
        },
        "bets": bets,
        "research_forecasts": research_forecasts,
    }
    if notes:
        payload["meta"]["notes"] = notes
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(OUT_PATH)
    print(f"[{SPORT}] Wrote {len(bets)} priced bets and {len(research_forecasts)} research forecasts -> {OUT_PATH}")


def _safe_float(val) -> float | None:
    try:
        number = float(val)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _tier(edge: float | None) -> str:
    for tier, threshold in (("Elite", .06), ("Strong", .03), ("Good", .01)):
        if edge is not None and edge >= threshold:
            return tier
    return "Standard"


def _timestamp(raw) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _american_price(value) -> float | None:
    if isinstance(value, bool):
        return None
    price = _safe_float(value)
    return price if price is not None and abs(price) >= 100 and price.is_integer() else None


def _team(value) -> str:
    if not isinstance(value, str):
        return ""
    key = " ".join(value.casefold().split())
    return "la clippers" if key == "los angeles clippers" else key


def _fetch_moneylines() -> tuple[list[MoneylineQuote], str]:
    """Fetch only the active moneyline market; historical files aren't live quotes."""
    key = os.getenv("ODDS_API_KEY")
    if not key:
        return [], "not_configured"

    import requests

    try:
        response = requests.get(
            ODDS_URL, params={
                "apiKey": key, "regions": "us", "bookmakers": BOOK,
                "markets": "h2h", "oddsFormat": "american",
            }, timeout=15,
        )
        response.raise_for_status()
        observed = datetime.now(timezone.utc)
        payload = response.json()
    except (requests.RequestException, ValueError):
        # A request exception may embed the URL and API key; don't publish it.
        return [], "request_failed"

    if not isinstance(payload, list):
        return [], "invalid_response"

    quotes = []
    for game in payload:
        if not isinstance(game, dict) or game.get("sport_key") != "basketball_nba":
            continue
        raw_home, raw_away = game.get("home_team"), game.get("away_team")
        home, away = _team(raw_home), _team(raw_away)
        tip = _timestamp(game.get("commence_time"))
        event_id = game.get("id")
        if not home or not away or home == away or not tip or tip <= observed:
            continue
        if not isinstance(event_id, str) or not event_id.strip():
            continue
        bookmakers = game.get("bookmakers")
        if not isinstance(bookmakers, list):
            continue
        books = [book for book in bookmakers
                 if isinstance(book, dict) and book.get("key") == BOOK]
        if len(books) != 1:
            continue
        book_markets = books[0].get("markets")
        if not isinstance(book_markets, list):
            continue
        markets = [market for market in book_markets
                   if isinstance(market, dict) and market.get("key") == "h2h"]
        if len(markets) != 1:
            continue
        market = markets[0]
        updated = _timestamp(market.get("last_update") or books[0].get("last_update"))
        if not updated or not timedelta(0) <= observed - updated <= MAX_QUOTE_AGE:
            continue
        outcomes = market.get("outcomes")
        if not isinstance(outcomes, list) or len(outcomes) != 2:
            continue
        if not all(isinstance(outcome, dict) for outcome in outcomes):
            continue
        prices = {_team(o.get("name")): _american_price(o.get("price")) for o in outcomes}
        if prices.keys() != {home, away} or prices[home] is None or prices[away] is None:
            continue
        quotes.append(MoneylineQuote(event_id, home, away, tip, updated, observed, prices[home], prices[away]))

    return quotes, "ok" if quotes else "no_eligible_quotes"


def _match_moneyline(quotes, home, away, tip, now) -> MoneylineQuote | None:
    """Require a unique event match and an actual observable pre-tip quote."""
    matching = [
        quote for quote in quotes
        if (quote.home, quote.away) == (_team(home), _team(away))
        and abs(quote.tip - tip) <= TIP_TOLERANCE
        and quote.updated <= quote.observed <= now < min(quote.tip, tip)
        and now - quote.updated <= MAX_QUOTE_AGE
    ]
    return matching[0] if len(matching) == 1 else None


def _implied(price: float) -> float:
    return 100 / (price + 100) if price > 0 else -price / (100 - price)


def main() -> int:
    today = datetime.now(tz=_ET).date()

    # NBA season: mid-October through June (regular season + playoffs)
    month = today.month
    if not ((month == 10 and today.day >= 15) or month in [11, 12, 1, 2, 3, 4, 5, 6]):
        _write([], "NBA off-season", status="off_season")
        return 0

    try:
        import pandas as pd
    except ImportError:
        _write([], "pandas not available", status="pipeline_failed")
        return 1

    # Try today's parquet first, then yesterday's
    df = None
    read_errors = []
    for delta in (0, 1):
        check_date = today - timedelta(days=delta)
        candidates = [
            Path(f"data_files/historical/predictions_{check_date}.parquet"),
            Path(f"data_files/predictions_{check_date}.parquet"),
            Path("data_files/predictions_today.parquet"),
        ]
        for p in candidates:
            if p.exists():
                try:
                    df = pd.read_parquet(p)
                    if "game_date" not in df.columns and (delta != 0 or p.name == "predictions_today.parquet"):
                        df = None
                        continue
                    break
                except Exception as exc:
                    read_errors.append(f"{p}: {exc}")
                    continue
        if df is not None:
            break

    if df is None:
        # Publish source health instead of silently retaining months-old picks.
        _write([], "; ".join(read_errors) or f"No predictions artifact for {today}; upstream pipeline has not produced current data", status="pipeline_failed" if read_errors else "pipeline_pending")
        return 1

    # Filter to today
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
        df = df[df["game_date"] == today]

    if df.empty:
        # An explicit empty current-day artifact is a successful no-picks run.
        _write([], f"No NBA games in prediction artifact for {today}")
        return 0

    if not {"home_team", "away_team"}.issubset(df.columns) or not any(field in df.columns for field in ("home_win_prob", "win_probability", "confidence")):
        _write([], "Prediction artifact is missing required team or probability columns", status="pipeline_failed")
        return 1

    bets = []
    research_forecasts = []
    withheld_count = 0
    check_time = datetime.now(timezone.utc)
    starts = pd.to_datetime(df.get("game_time_utc", pd.Series(index=df.index, dtype=object)),
                            utc=True, errors="coerce")
    statuses = pd.to_numeric(df.get("event_status_id", pd.Series(index=df.index, dtype=object)),
                             errors="coerce")
    eligible = (starts > check_time) & (starts.dt.tz_convert(_ET).dt.date == today) & (statuses == 1)
    quotes, quote_feed_status = _fetch_moneylines() if eligible.any() else ([], "not_requested")
    now_utc = datetime.now(timezone.utc)
    for _, row in df.iterrows():
        home = str(row.get("home_team", ""))
        away = str(row.get("away_team", ""))
        game = f"{away} @ {home}"
        raw_id = row.get("game_id")
        event_id = str(raw_id).strip() if pd.notna(raw_id) else ""
        start_utc = pd.to_datetime(row.get("game_time_utc"), utc=True, errors="coerce")
        status_id = _safe_float(row.get("event_status_id"))
        if not event_id or pd.isna(start_utc) or status_id is None:
            research_forecasts.append({
                "game_date": str(today), "game": game, "home_team": home, "away_team": away,
                "event_id": event_id or None,
                "scheduled_start_utc": None if pd.isna(start_utc) else start_utc.isoformat(),
                "reason": "event_identity_or_schedule_unverified",
            })
            continue
        event = {
            "event_id": event_id,
            "scheduled_start": start_utc.isoformat(),
            "game_time": start_utc.isoformat(),
            "event_status_id": int(status_id),
        }
        if status_id != 1 or start_utc <= now_utc or start_utc.tz_convert(_ET).date() != today:
            withheld_count += 1
            continue

        home_prob = _safe_float(row.get("home_win_prob", row.get("win_probability", row.get("confidence"))))
        if home_prob is None or not 0 <= home_prob <= 1:
            research_forecasts.append({
                "game_date": str(today), "game": game, "home_team": home, "away_team": away,
                **event, "reason": "invalid_probability",
            })
            continue

        # Don't promote old predictions merely because their parquet has an
        # edge-looking number. Price the forecast at export from a paired quote.
        quote = (_match_moneyline(quotes, home, away, start_utc, now_utc)
                 if "home_win_prob" in row else None)
        if quote is None:
            research_forecasts.append({
                "game_date": str(today), "game": game, "home_team": home, "away_team": away,
                "pick": home if home_prob >= .5 else away,
                "confidence": max(home_prob, 1 - home_prob), **event,
                "reason": "missing_price_edge_or_quote_timestamp",
            })
            continue

        home_raw, away_raw = _implied(quote.home_price), _implied(quote.away_price)
        signed_edge = home_prob - home_raw / (home_raw + away_raw)
        select_home = signed_edge >= 0
        conf = home_prob if select_home else 1 - home_prob
        odds_value = quote.home_price if select_home else quote.away_price
        edge = abs(signed_edge)
        # Preserve the existing de-vigged edge/confidence gates; also make sure
        # the offered price itself beats break-even, not just fair market odds.
        if edge < 0.01 or conf < 0.52 or conf <= _implied(odds_value):
            continue

        edge = round(edge, 4)
        bet = {
            **event,
            "game_date": str(today),
            "game": game,
            "home_team": home,
            "away_team": away,
            "bet_type": "Moneyline",
            "pick": home if select_home else away,
            "confidence": conf,
            "edge": edge,
            "tier": _tier(edge),
            "odds": odds_value,
            "bookmaker": BOOK,
            "odds_source": "the_odds_api",
            "odds_provider_event_id": quote.provider_event_id,
            "quote_observed_at": quote.observed.isoformat(),
            "quote_updated_at": quote.updated.isoformat(),
            "line": None,
            "notes": None,
        }
        bets.append(bet)

    notes = "" if bets else f"No qualifying priced NBA picks for {today}"
    if research_forecasts:
        notes += f"; {len(research_forecasts)} unpriced or unverified forecasts retained as research-only"
    if withheld_count:
        notes += f"; {withheld_count} started or non-scheduled events withheld"
    _write(
        bets, notes, status="ok" if bets else "no_picks",
        research_forecasts=research_forecasts, withheld_count=withheld_count,
        quote_feed_status=quote_feed_status,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
