"""
Tests for the live odds feed from The Odds API.

HTTP calls are mocked, so these tests need no API key or network access.
"""

import logging
import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from ingest.live_data_fetcher import LiveNBADataFetcher  # noqa: E402
from ingest.realtime_odds_integration import (  # noqa: E402
    RealTimeOddsIntegrator,
    attach_odds_to_games,
)
from predict.predict_games import NBAPredictor  # noqa: E402
from stake.kelly_criterion import calculate_daily_bets  # noqa: E402

SECRET = "test-secret-key-123"


def _book(key, home_price, away_price, last_update, home="Golden State Warriors", away="Boston Celtics"):
    return {
        'key': key,
        'last_update': '2026-01-10T17:00:00Z',
        'markets': [{
            'key': 'h2h',
            'last_update': last_update,
            'outcomes': [
                {'name': home, 'price': home_price},
                {'name': away, 'price': away_price},
            ],
        }],
    }


def _api_response():
    """Two games in The Odds API /odds format (decimal prices)."""
    return [
        {
            'id': 'evt1',
            'commence_time': '2026-01-11T00:30:00Z',  # 7:30pm Jan 10 in New York
            'home_team': 'Golden State Warriors',
            'away_team': 'Boston Celtics',
            'bookmakers': [
                _book('fanduel', 1.80, 2.10, '2026-01-10T17:50:00Z'),
                _book('draftkings', 1.85, 2.00, '2026-01-10T17:55:00Z'),
            ],
        },
        {
            'id': 'evt2',
            'commence_time': '2026-01-11T03:00:00Z',
            'home_team': 'Los Angeles Lakers',
            'away_team': 'Miami Heat',
            'bookmakers': [
                # DraftKings quotes only one side, so FanDuel is used.
                _book('draftkings', 1.90, None, '2026-01-10T17:40:00Z', 'Los Angeles Lakers', 'Miami Heat'),
                _book('fanduel', 1.95, 1.95, '2026-01-10T17:45:00Z', 'Los Angeles Lakers', 'Miami Heat'),
            ],
        },
    ]


def _integrator():
    return RealTimeOddsIntegrator(odds_api_key=SECRET, bookmakers=['draftkings', 'fanduel'], regions='us')


def _games():
    return pd.DataFrame({
        'game_id': ['nba1', 'nba2', 'nba3'],
        'game_date': [date(2026, 1, 10)] * 3,
        'home_team': ['GS', 'LAL', 'DEN'],  # ESPN-style 'GS' must match 'GSW'
        'away_team': ['BOS', 'MIA', 'PHX'],
        'home_odds': [None] * 3,
        'away_odds': [None] * 3,
    })


def test_parse_uses_preferred_bookmaker_and_its_quote_time():
    odds = _integrator().parse_odds_response(_api_response()).set_index('odds_event_id')

    gsw = odds.loc['evt1']
    assert (gsw['home_team'], gsw['away_team']) == ('GSW', 'BOS')
    assert (gsw['home_odds'], gsw['away_odds']) == (1.85, 2.00)
    assert gsw['odds_bookmaker'] == 'draftkings'
    assert gsw['odds_timestamp'] == pd.Timestamp('2026-01-10T17:55:00Z')


def test_parse_falls_back_to_next_bookmaker_when_a_side_is_missing():
    odds = _integrator().parse_odds_response(_api_response()).set_index('odds_event_id')

    lal = odds.loc['evt2']
    assert lal['odds_bookmaker'] == 'fanduel'
    assert (lal['home_odds'], lal['away_odds']) == (1.95, 1.95)
    assert lal['odds_timestamp'] == pd.Timestamp('2026-01-10T17:45:00Z')


def test_parse_skips_games_without_usable_prices():
    data = _api_response()
    data[0]['bookmakers'] = [_book('draftkings', 1.0, 2.0, '2026-01-10T17:55:00Z')]

    odds = _integrator().parse_odds_response(data)

    assert list(odds['odds_event_id']) == ['evt2']


def test_request_sends_key_and_decimal_moneyline_params():
    response = MagicMock(status_code=200, headers={'x-requests-remaining': '480'})
    response.json.return_value = _api_response()
    with patch('ingest.realtime_odds_integration.requests.get', return_value=response) as get:
        odds = _integrator().get_current_nba_odds()

    params = get.call_args.kwargs['params']
    assert params['apiKey'] == SECRET
    assert params['markets'] == 'h2h' and params['oddsFormat'] == 'decimal'
    assert params['bookmakers'] == 'draftkings,fanduel'
    assert len(odds) == 2


@pytest.mark.parametrize("failure", ["http_401", "connection_error", "bad_json"])
def test_failures_return_no_odds_and_never_log_the_key(failure, caplog):
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = _api_response()
    kwargs = {'return_value': response}
    if failure == "http_401":
        response.status_code = 401
    elif failure == "connection_error":
        kwargs = {'side_effect': requests.ConnectionError(
            f"Max retries exceeded with url: /v4/sports/basketball_nba/odds?apiKey={SECRET}")}
    else:
        response.json.side_effect = ValueError("not json")

    with caplog.at_level(logging.DEBUG), patch('ingest.realtime_odds_integration.requests.get', **kwargs):
        odds = _integrator().get_current_nba_odds()

    assert odds.empty
    assert SECRET not in caplog.text


def test_no_key_means_no_request(monkeypatch):
    monkeypatch.delenv('ODDS_API_KEY', raising=False)
    with patch('ingest.realtime_odds_integration.load_dotenv', None), \
            patch('ingest.realtime_odds_integration.requests.get') as get:
        odds = RealTimeOddsIntegrator().get_current_nba_odds()

    assert odds.empty
    get.assert_not_called()


def test_attach_matches_by_team_and_eastern_date():
    odds = _integrator().parse_odds_response(_api_response())
    games = attach_odds_to_games(_games(), odds).set_index('game_id')

    assert games.loc['nba1', 'home_odds'] == 1.85
    assert games.loc['nba1', 'odds_timestamp'] == pd.Timestamp('2026-01-10T17:55:00Z')
    assert games.loc['nba2', 'odds_bookmaker'] == 'fanduel'
    # No quote for DEN-PHX: odds stay missing, so the game is never bet.
    assert np.isnan(games.loc['nba3', 'home_odds'])
    assert pd.isna(games.loc['nba3', 'odds_timestamp'])
    # The scheduled start comes along, so games already under way can be rejected.
    assert games.loc['nba1', 'commence_time'] == pd.Timestamp('2026-01-11T00:30:00Z')
    assert pd.isna(games.loc['nba3', 'commence_time'])


def test_attach_ignores_same_matchup_on_another_date():
    odds = _integrator().parse_odds_response(_api_response())
    games = _games()
    games['game_date'] = [date(2026, 1, 12)] * 3

    attached = attach_odds_to_games(games, odds)

    assert attached['home_odds'].isna().all()


def test_fetcher_uses_simulated_untimestamped_odds_without_key(monkeypatch):
    monkeypatch.delenv('ODDS_API_KEY', raising=False)
    with patch('ingest.realtime_odds_integration.load_dotenv', None):
        games = LiveNBADataFetcher().add_current_odds(_games())

    assert games['home_odds'].notna().all()
    assert 'odds_timestamp' not in games.columns or games['odds_timestamp'].isna().all()


def test_fetcher_uses_odds_api_when_key_is_set(monkeypatch):
    monkeypatch.setenv('ODDS_API_KEY', SECRET)
    odds = _integrator().parse_odds_response(_api_response())
    with patch.object(RealTimeOddsIntegrator, 'get_current_nba_odds', return_value=odds):
        games = LiveNBADataFetcher().add_current_odds(_games())

    assert games.set_index('game_id').loc['nba1', 'odds_bookmaker'] == 'draftkings'
    assert games['odds_timestamp'].notna().sum() == 2


def _recent_history():
    """(FeatureEngineer, completed games) for the four test teams, ending the day before."""
    import polars as pl
    from datetime import timedelta
    from features.build_features import FeatureEngineer

    engineer = FeatureEngineer.__new__(FeatureEngineer)
    engineer.config = {'lookback_games': 10, 'min_games_for_rolling': 3}
    rows = []
    pairs = [('GSW', 'BOS'), ('LAL', 'MIA'), ('BOS', 'LAL'), ('MIA', 'GSW')]
    for day in range(8):
        for slot, (home, away) in enumerate(pairs[day % 2::2]):
            pts_home, pts_away = 110 + day, 104 + slot
            row = {
                'game_id': f'h{day}{slot}', 'game_date': date(2026, 1, 9) - timedelta(days=day),
                'season_id': 22025, 'team_name_home': home, 'team_name_away': away,
                'team_abbreviation_home': home, 'team_abbreviation_away': away,
                'pts_home': pts_home, 'pts_away': pts_away,
                'home_win': pts_home > pts_away, 'away_win': pts_away > pts_home,
            }
            for stat in ('fg_pct', 'fg3_pct', 'ft_pct', 'reb', 'ast', 'stl', 'blk', 'tov'):
                row[f'{stat}_home'] = row[f'{stat}_away'] = 0.5
            rows.append(row)
    return engineer, pl.DataFrame(rows)


class _FavourHome:
    """Stub model: home rows win 70% of the time, away rows 30%."""

    def predict_proba(self, features):
        home = features['is_home'].to_numpy() == 1
        p = np.where(home, 0.7, 0.3)
        return np.column_stack([1 - p, p])

    def predict(self, features):
        return (self.predict_proba(features)[:, 1] > 0.5).astype(int)


def test_real_odds_flow_through_to_bet_sizing():
    """Fresh Odds API quotes keep their timestamp through prediction and get sized."""
    odds = _integrator().parse_odds_response(_api_response())
    games = attach_odds_to_games(_games(), odds).dropna(subset=['home_odds'])

    predictor = NBAPredictor.__new__(NBAPredictor)
    predictor.model = _FavourHome()
    predictor.feature_columns = ['is_home', 'avg_pts_last_10']
    predictor.metadata = {}
    predictor._history_cache = _recent_history()  # team stats from completed games
    with patch('predict.predict_games.LiveNBADataFetcher', None):
        predictions = predictor.calculate_betting_edges(predictor.predict_games(games))

    assert 'odds_timestamp' in predictions.columns
    assert (predictions['features_source'] == 'game_history').all()

    fresh = pd.Timestamp('2026-01-10T18:00:00Z')
    bets, _ = calculate_daily_bets(predictions, 10000, now=fresh)
    assert bets['recommended_bet'].any()
    assert bets.loc[bets['recommended_bet'], 'exclusion_reason'].isna().all()

    later = fresh + pd.Timedelta(hours=2)
    stale_bets, _ = calculate_daily_bets(predictions, 10000, now=later)
    assert not stale_bets['recommended_bet'].any()
    assert set(stale_bets['exclusion_reason'].dropna()) <= {'stale_odds', 'below_min_edge'}



def test_games_under_way_are_never_bet():
    """After tip-off the API quotes live in-game odds; the pre-game model must not bet them."""
    odds = _integrator().parse_odds_response(_api_response())
    games = attach_odds_to_games(_games(), odds).dropna(subset=['home_odds'])

    predictor = NBAPredictor.__new__(NBAPredictor)
    predictor.model = _FavourHome()
    predictor.feature_columns = ['is_home', 'avg_pts_last_10']
    predictor.metadata = {}
    predictor._history_cache = _recent_history()
    with patch('predict.predict_games.LiveNBADataFetcher', None):
        predictions = predictor.calculate_betting_edges(predictor.predict_games(games))
    assert predictions['commence_time'].notna().all()

    # 01:00 UTC: GSW-BOS (00:30) has started, LAL-MIA (03:00) has not. Odds are fresh.
    now = pd.Timestamp('2026-01-11T01:00:00Z')
    predictions['odds_timestamp'] = now - pd.Timedelta(minutes=1)
    bets, _ = calculate_daily_bets(predictions, 10000, now=now)

    by_game = bets.set_index('game_id')
    assert by_game.loc['nba1', 'exclusion_reason'] == 'game_started'
    assert not by_game.loc['nba1', 'recommended_bet']
    assert by_game.loc['nba2', 'exclusion_reason'] != 'game_started'


def test_unknown_start_time_is_never_bet():
    predictions = pd.DataFrame({
        'game_id': ['g1'], 'best_bet_prob': [0.6], 'best_bet_odds': [2.0], 'best_bet_edge': [0.1],
        'odds_timestamp': [pd.Timestamp('2026-01-10T18:00:00Z')], 'commence_time': [pd.NaT],
    })
    bets, _ = calculate_daily_bets(predictions, 10000, now=pd.Timestamp('2026-01-10T18:01:00Z'))
    assert bets.loc[0, 'exclusion_reason'] == 'missing_start_time'


def test_start_time_falls_back_to_the_scoreboard_time():
    games = _games().head(1).assign(home_odds=1.9, away_odds=1.9, game_time='2026-01-11T00:30Z')

    predictor = NBAPredictor.__new__(NBAPredictor)
    predictor.model = _FavourHome()
    predictor.feature_columns = ['is_home', 'avg_pts_last_10']
    predictor.metadata = {}
    predictor._history_cache = _recent_history()
    predictions = predictor.predict_games(games)

    assert predictions.loc[0, 'commence_time'] == pd.Timestamp('2026-01-11T00:30:00Z')
