"""
Live team features come from completed games, computed with the training feature code.

Uses synthetic game history; no data files or network access needed.
"""

import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))
sys.path.append(str(Path(__file__).parent))

from test_build_features import TEAMS, _engineer, _game, _random_league, _team_games  # noqa: E402
from predict.predict_games import NBAPredictor  # noqa: E402
from stake.kelly_criterion import KellyCriterion  # noqa: E402

FEATURES = [
    'avg_pts_last_3', 'avg_pts_allowed_last_3', 'avg_point_diff_last_3', 'win_pct_last_3',
    'win_pct_last_5', 'avg_point_diff_last_5', 'rest_days', 'game_number_in_season',
    'season_win_pct', 'season_avg_pts', 'season_avg_pts_allowed', 'games_played',
]


def _same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and math.isclose(float(a), float(b)))


def test_live_features_match_training_features_for_the_same_game():
    """Train/serve parity: features for a game computed live from earlier games
    equal the features training computes for that game."""
    games = _random_league(seed=4)
    engineer = _engineer(min_games=0)
    training = _team_games(games, engineer)

    for game in games.sample(12, seed=2).iter_rows(named=True):
        live = engineer.matchup_features(
            games, game['team_abbreviation_home'], game['team_abbreviation_away'], game['game_date'])
        for side, team in (('home', game['team_name_home']), ('away', game['team_name_away'])):
            expected = training.filter(
                (pl.col('game_id') == game['game_id']) & (pl.col('team_name') == team)).row(0, named=True)
            for column in FEATURES:
                assert _same(live[side][column], expected[column]), (game['game_id'], side, column)


def test_live_features_ignore_games_on_or_after_the_game_date():
    games = _random_league(seed=4)
    engineer = _engineer(min_games=0)
    cutoff = sorted(games['game_date'].unique().to_list())[25]

    with_future = engineer.matchup_features(games, 'ATL', 'BOS', cutoff)
    without_future = engineer.matchup_features(games.filter(pl.col('game_date') < cutoff), 'ATL', 'BOS', cutoff)

    for column in FEATURES:
        assert _same(with_future['home'][column], without_future['home'][column]), column
    assert with_future['home_as_of'] < cutoff


def test_teams_get_their_own_features():
    games = _random_league(seed=4)
    upcoming = games['game_date'].max() + timedelta(days=2)

    matchup = _engineer().matchup_features(games, 'ATL', 'BOS', upcoming)

    assert matchup['home']['is_home'] is True and matchup['away']['is_home'] is False
    assert matchup['home']['team_name'] == 'ATL' and matchup['away']['team_name'] == 'BOS'
    assert matchup['home']['season_avg_pts'] != matchup['away']['season_avg_pts']


def test_unknown_team_has_no_features():
    games = _random_league(seed=4)
    assert _engineer().matchup_features(games, 'ATL', 'XYZ', date(2024, 1, 1)) is None


def test_new_season_restarts_season_stats():
    games = _random_league(seed=4)
    next_season = games['game_date'].max() + timedelta(days=200)

    matchup = _engineer().matchup_features(games, 'ATL', 'BOS', next_season)

    assert matchup['home']['season_win_pct'] is None
    assert matchup['home']['game_number_in_season'] == 1
    assert matchup['home']['rest_days'] == 2


def test_load_game_history_combines_files_without_duplicates(tmp_path):
    games = _random_league(seed=4).with_columns(pl.col('game_date').cast(pl.Utf8))
    first, second = games.head(30), games.tail(60)  # 10 games overlap
    first.write_csv(tmp_path / 'games_2022_2023.csv')
    second.write_csv(tmp_path / 'games_2023_2024.csv')

    history = _engineer().load_game_history(sorted(tmp_path.glob('games_*.csv')))

    assert history.height == games.height
    assert history['game_id'].n_unique() == games.height


def _predictor(history=None):
    class _Model:
        def predict_proba(self, features):
            p = np.full(len(features), 0.5)
            return np.column_stack([1 - p, p])

        def predict(self, features):
            return np.zeros(len(features), dtype=int)

    predictor = NBAPredictor.__new__(NBAPredictor)
    predictor.model = _Model()
    predictor.feature_columns = ['is_home', 'avg_pts_last_3', 'season_win_pct']
    predictor.metadata = {}
    predictor._history_cache = history
    return predictor


def _upcoming(home, away, game_date):
    return pd.DataFrame([{'game_id': 'live1', 'game_date': game_date, 'home_team': home,
                          'away_team': away, 'home_odds': 1.9, 'away_odds': 1.9}])


def test_predictor_uses_game_history_and_reports_its_age():
    games = _random_league(seed=4)
    last = games['game_date'].max()
    predictor = _predictor((_engineer(), games))

    predictions = predictor.predict_games(_upcoming('ATL', 'BOS', last + timedelta(days=3)))

    assert predictions.loc[0, 'features_source'] == 'game_history'
    assert predictions.loc[0, 'stats_age_days'] >= 3
    features = predictor.prepare_prediction_features(_upcoming('ATL', 'BOS', last + timedelta(days=3)))
    assert features.loc[0, 'avg_pts_last_3'] != features.loc[1, 'avg_pts_last_3']


def test_predictor_marks_placeholder_stats_without_history():
    predictions = _predictor(None).predict_games(_upcoming('LAL', 'BOS', date(2026, 1, 10)))
    assert predictions.loc[0, 'features_source'] == 'placeholder'


def test_predictor_marks_teams_missing_from_history():
    games = _random_league(seed=4)
    predictions = _predictor((_engineer(), games)).predict_games(_upcoming('ATL', 'XYZ', date(2024, 1, 1)))
    assert predictions.loc[0, 'features_source'] == 'missing_team_history'


def _bet_frame(**extra):
    frame = pd.DataFrame({
        'game_id': ['g1'], 'best_bet_prob': [0.6], 'best_bet_odds': [2.0], 'best_bet_edge': [0.1],
        'odds_timestamp': [pd.Timestamp('2026-01-10 18:00', tz='UTC')],
    })
    for column, value in extra.items():
        frame[column] = [value]
    return frame


NOW = pd.Timestamp('2026-01-10 18:05', tz='UTC')


@pytest.mark.parametrize("source, age, reason", [
    ('placeholder', None, 'placeholder_team_stats'),
    ('missing_team_history', None, 'placeholder_team_stats'),
    ('game_history', 8, 'stale_team_stats'),
    ('game_history', 2, None),
])
def test_bets_require_recent_real_team_stats(source, age, reason):
    kelly = KellyCriterion({'min_edge': 0.02, 'max_bet_size': 0.1, 'kelly_fraction': 0.5, 'max_stats_age_days': 7})
    result = kelly.calculate_bet_sizes(_bet_frame(features_source=source, stats_age_days=age), 10000, now=NOW)

    assert result.loc[0, 'exclusion_reason'] == reason
    assert bool(result.loc[0, 'recommended_bet']) is (reason is None)


def test_team_names_follow_the_team_code_across_sources(tmp_path):
    """Kaggle says "Los Angeles Clippers", ESPN "LA Clippers": one team, one history."""
    old = _random_league(seed=4).with_columns(pl.col('game_date').cast(pl.Utf8))
    old.write_csv(tmp_path / 'games_2023_2024.csv')
    last = old.tail(1).row(0, named=True)
    new = old.tail(1).with_columns(
        pl.lit('live1').alias('game_id'),
        pl.lit(str(date.fromisoformat(last['game_date']) + timedelta(days=3))).alias('game_date'),
        (pl.lit('New ') + pl.col('team_name_home')).alias('team_name_home'),
    )
    new.write_csv(tmp_path / 'games_live_2024_25.csv')

    history = _engineer().load_game_history(sorted(tmp_path.glob('games_*.csv')))

    team = last['team_abbreviation_home']
    names = set(history.filter(pl.col('team_abbreviation_home') == team)['team_name_home']) | \
        set(history.filter(pl.col('team_abbreviation_away') == team)['team_name_away'])
    assert names == {'New ' + last['team_name_home']}
    assert history.height == old.height + 1


def test_games_files_with_kaggle_timestamps_load(tmp_path):
    games = _random_league(seed=4).with_columns(
        (pl.col('game_date').cast(pl.Utf8) + ' 00:00:00').alias('game_date'))
    games.write_csv(tmp_path / 'games_2000_2001.csv')

    history = _engineer().load_game_history([tmp_path / 'games_2000_2001.csv'])

    assert history['game_date'].dtype == pl.Date
    assert history['game_date'].min() == _random_league(seed=4)['game_date'].min()


def test_predictions_say_when_the_model_is_a_fallback():
    predictor = _predictor(None)
    predictor.is_fallback = True
    assert bool(predictor.predict_games(_upcoming('LAL', 'BOS', date(2026, 1, 10))).loc[0, 'model_is_fallback'])

    predictor.is_fallback = False
    assert not bool(predictor.predict_games(_upcoming('LAL', 'BOS', date(2026, 1, 10))).loc[0, 'model_is_fallback'])


def test_fallback_model_predictions_are_never_bet():
    kelly = KellyCriterion({'min_edge': 0.02, 'max_bet_size': 0.1, 'kelly_fraction': 0.5})
    frame = pd.concat([_bet_frame(features_source='game_history', stats_age_days=1, model_is_fallback=True),
                       _bet_frame(features_source='game_history', stats_age_days=1, model_is_fallback=False)],
                      ignore_index=True)

    result = kelly.calculate_bet_sizes(frame, 10000, now=NOW)

    by_model = result.set_index('model_is_fallback')
    assert by_model.loc[True, 'exclusion_reason'] == 'fallback_model'
    assert by_model.loc[False, 'exclusion_reason'] is None
    assert not by_model.loc[True, 'recommended_bet'] and by_model.loc[False, 'recommended_bet']
