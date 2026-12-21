"""Feed health and pick-side regressions using real parquet artifacts."""
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests

from scripts import export_best_bets as exporter


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 10, 24, 16, tzinfo=timezone.utc).astimezone(tz)


class GridExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / "data_files/best_bets_today.json"
        self.output.parent.mkdir(parents=True)
        self.patches = [patch.object(exporter, "OUT_PATH", self.output),
                        patch.object(exporter, "datetime", Clock),
                        patch.dict(os.environ, {"ODDS_API_KEY": ""})]
        for item in self.patches:
            item.start()
        self.cwd = Path.cwd()
        os.chdir(self.root)

    def tearDown(self):
        os.chdir(self.cwd)
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def payload(self):
        return json.loads(self.output.read_text(encoding="utf-8"))

    def save(self, frame, day="2026-10-24"):
        path = self.root / f"data_files/historical/predictions_{day}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    def test_missing_predictions_replace_old_export_with_pending_health(self):
        self.output.write_text('{"meta":{"generated_at":"2026-06-09T11:00:00Z"},"bets":[]}', encoding="utf-8")
        self.assertEqual(exporter.main(), 1)
        self.assertEqual(self.payload()["meta"]["status"], "pipeline_pending")
        self.assertTrue(self.payload()["meta"]["generated_at"].startswith("2026-10-24"))

    def test_successful_empty_artifact_is_no_picks(self):
        self.save(pd.DataFrame())
        self.assertEqual(exporter.main(), 0)
        self.assertEqual(self.payload()["meta"]["status"], "no_picks")

    def test_undated_yesterday_rows_are_never_relabelled_as_today(self):
        self.save(pd.DataFrame([{"home_team": "Home", "away_team": "Away", "home_win_prob": .7}]), day="2026-10-23")
        self.assertEqual(exporter.main(), 1)
        self.assertEqual(self.payload()["bets"], [])

    def fixture(self, **overrides):
        return dict({"game_id": "espn:401",
                     "game_time_utc": "2026-10-24T19:00:00Z",
                     "event_status_id": 1, "home_team": "Los Angeles Clippers",
                     "away_team": "Boston Celtics", "home_win_prob": .30}, **overrides)

    def api_game(self, *, updated="2026-10-24T15:30:00Z",
                 commence="2026-10-24T19:00:00Z", away_price=125):
        return {
            "id": "odds-api-event-id", "sport_key": "basketball_nba",
            "home_team": "LA Clippers", "away_team": "Boston Celtics",
            "commence_time": commence,
            "bookmakers": [{
                "key": "draftkings", "last_update": "2026-10-24T15:45:00Z",
                "markets": [{"key": "h2h", "last_update": updated,
                             "outcomes": [{"name": "LA Clippers", "price": -150},
                                          {"name": "Boston Celtics", "price": away_price}]}],
            }],
        }

    def run_with_quotes(self, games):
        with patch.dict(os.environ, {"ODDS_API_KEY": "test-key"}), patch("requests.get") as fetch:
            fetch.return_value.json.return_value = games
            self.assertEqual(exporter.main(), 0)
            self.assertEqual(fetch.call_args.kwargs["params"]["markets"], "h2h")
            self.assertEqual(fetch.call_args.kwargs["params"]["bookmakers"], "draftkings")
        return self.payload()

    def test_away_value_pick_uses_exact_paired_quote_and_away_probability(self):
        self.save(pd.DataFrame([self.fixture()]))
        bet = self.run_with_quotes([self.api_game()])["bets"][0]
        self.assertEqual((bet["pick"], bet["confidence"], bet["odds"], bet["tier"]),
                         ("Boston Celtics", .7, 125, "Elite"))
        self.assertAlmostEqual(bet["edge"], .2745, places=4)
        self.assertEqual(bet["event_id"], "espn:401")
        self.assertEqual(bet["odds_provider_event_id"], "odds-api-event-id")
        self.assertEqual(bet["quote_updated_at"], "2026-10-24T15:30:00+00:00")
        self.assertEqual(bet["quote_observed_at"], "2026-10-24T16:00:00+00:00")
        self.assertEqual(bet["game_time"], "2026-10-24T19:00:00+00:00")
        self.assertIsNone(bet["line"])

    def test_home_value_uses_home_price_even_when_outcomes_reordered(self):
        self.save(pd.DataFrame([self.fixture(home_win_prob=.75)]))
        game = self.api_game()
        game["bookmakers"][0]["markets"][0]["outcomes"].reverse()
        bet = self.run_with_quotes([game])["bets"][0]
        self.assertEqual((bet["pick"], bet["odds"]), ("Los Angeles Clippers", -150))

    def test_ambiguous_match_is_research_only(self):
        self.save(pd.DataFrame([self.fixture()]))
        result = self.run_with_quotes([self.api_game(), dict(self.api_game(), id="another-event")])
        self.assertEqual(result["bets"], [])
        self.assertEqual(result["meta"]["research_forecast_count"], 1)

    def test_missing_fresh_unambiguous_paired_quote_does_not_publish(self):
        self.save(pd.DataFrame([self.fixture()]))
        bad_games = [
            dict(self.api_game(), bookmakers=1),
            self.api_game(updated="2026-10-24T13:00:00Z"),  # stale
            self.api_game(updated="2026-10-24T16:30:00Z"),  # future
            self.api_game(updated="2026-10-24T15:30:00"),   # unzoned
            self.api_game(away_price=None),
            self.api_game(away_price=50),
            self.api_game(commence="2026-10-24T19:30:00Z"),
            self.api_game(commence="2026-10-24T15:59:00Z"),
        ]
        for game in bad_games:
            with self.subTest(game=game):
                result = self.run_with_quotes([game])
                self.assertEqual(result["bets"], [])
                self.assertEqual(result["meta"]["research_forecast_count"], 1)

    def test_positive_de_vigged_edge_does_not_bypass_break_even(self):
        self.save(pd.DataFrame([self.fixture(home_win_prob=.59)]))
        result = self.run_with_quotes([self.api_game()])
        self.assertEqual(result["bets"], [])  # .59 is above fair, below .60 at -150.
        self.assertEqual(result["meta"]["research_forecast_count"], 0)

    def test_failed_odds_request_preserves_research_without_leaking_key(self):
        self.save(pd.DataFrame([self.fixture()]))
        with patch.dict(os.environ, {"ODDS_API_KEY": "test-key"}), \
             patch("requests.get", side_effect=requests.RequestException("secret test-key")):
            self.assertEqual(exporter.main(), 0)
        result = self.payload()
        self.assertEqual(result["bets"], [])
        self.assertEqual(result["meta"]["quote_feed_status"], "request_failed")
        self.assertEqual(result["meta"]["research_forecast_count"], 1)
        self.assertNotIn("test-key", self.output.read_text())

    def test_old_prediction_artifact_prices_never_stand_in_for_live_quote(self):
        self.save(pd.DataFrame([self.fixture(odds=125, edge=-.15,
                                             odds_timestamp_utc="2026-10-24T15:30:00Z")]))
        self.assertEqual(exporter.main(), 0)
        self.assertEqual(self.payload()["meta"]["quote_feed_status"], "not_configured")
        self.assertEqual(self.payload()["meta"]["research_forecast_count"], 1)
        self.assertEqual(self.payload()["bets"], [])

    def test_after_midnight_utc_game_still_joins_eastern_slate(self):
        tip = "2026-10-25T01:00:00Z"
        self.save(pd.DataFrame([self.fixture(game_time_utc=tip)]))
        result = self.run_with_quotes([self.api_game(commence=tip)])
        self.assertEqual(result["meta"]["slate_date"], "2026-10-24")
        self.assertEqual(result["bets"][0]["scheduled_start"], "2026-10-25T01:00:00+00:00")

    def test_unpriced_forecasts_are_research_only(self):
        self.save(pd.DataFrame([{
            "game_id": "0022600002", "game_time_utc": "2026-10-24T19:00:00Z", "event_status_id": 1,
            "home_team": "Home", "away_team": "Away", "home_win_prob": .7,
            "edge": float("nan"), "odds": float("inf"),
        }]))
        self.assertEqual(exporter.main(), 0)
        self.assertEqual(self.payload()["bets"], [])
        self.assertEqual(self.payload()["meta"]["research_forecast_count"], 1)
        self.assertEqual(self.payload()["research_forecasts"][0]["reason"], "missing_price_edge_or_quote_timestamp")

    def test_expired_event_is_withheld(self):
        self.save(pd.DataFrame([{
            "game_id": "0022600003", "game_time_utc": "2026-10-24T15:00:00Z", "event_status_id": 1,
            "home_team": "Home", "away_team": "Away", "home_win_prob": .7,
            "edge": .04, "odds": 110, "odds_timestamp_utc": "2026-10-24T14:00:00Z",
        }]))
        self.assertEqual(exporter.main(), 0)
        self.assertEqual(self.payload()["bets"], [])
        self.assertEqual(self.payload()["meta"]["withheld_event_count"], 1)

    def test_corrupt_parquet_is_failure(self):
        path = self.root / "data_files/historical/predictions_2026-10-24.parquet"
        path.parent.mkdir(parents=True)
        path.write_text("broken")
        self.assertEqual(exporter.main(), 1)
        self.assertEqual(self.payload()["meta"]["status"], "pipeline_failed")


if __name__ == "__main__":
    unittest.main()
