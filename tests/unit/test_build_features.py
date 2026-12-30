"""
Leakage and correctness tests for feature engineering.

Features for a game may only use information from earlier games. These tests
run the feature steps on synthetic games, so no data files are needed.
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from features.build_features import FeatureEngineer  # noqa: E402

TEAMS = ['ATL', 'BOS', 'CHI', 'DEN']
STATS = ['fg_pct', 'fg3_pct', 'ft_pct', 'reb', 'ast', 'stl', 'blk', 'tov']


def _engineer(min_games: int = 3, lookback: int = 3) -> FeatureEngineer:
    engineer = FeatureEngineer.__new__(FeatureEngineer)
    engineer.config = {'lookback_games': lookback, 'min_games_for_rolling': min_games}
    return engineer


def _game(game_id, game_date, season_id, home, away, pts_home, pts_away):
    row = {
        'game_id': game_id, 'game_date': game_date, 'season_id': season_id,
        'team_name_home': home, 'team_name_away': away,
        'team_abbreviation_home': home, 'team_abbreviation_away': away,
        'pts_home': pts_home, 'pts_away': pts_away,
        'home_win': pts_home > pts_away, 'away_win': pts_away > pts_home,
    }
    for stat in STATS:
        row[f'{stat}_home'] = 0.5
        row[f'{stat}_away'] = 0.5
    return row


def _random_league(seed: int = 0) -> pl.DataFrame:
    """Two seasons, four teams, two games per date with random scores."""
    rng = np.random.default_rng(seed)
    rows = []
    for season_id, start in ((22022, date(2022, 10, 18)), (22023, date(2023, 10, 24))):
        for day in range(20):
            game_date = start + timedelta(days=2 * day)
            order = rng.permutation(TEAMS)
            for slot in range(2):
                home, away = order[2 * slot], order[2 * slot + 1]
                pts_home, pts_away = rng.integers(90, 130, size=2)
                if pts_home == pts_away:
                    pts_home += 1
                rows.append(_game(f'{season_id}_{day}_{slot}', game_date, season_id,
                                  home, away, int(pts_home), int(pts_away)))
    return pl.DataFrame(rows)


def _one_team_season() -> pl.DataFrame:
    """Team A plays 12 games every 2 days vs B: wins the first 6, loses the last 6."""
    rows = []
    for i in range(12):
        a_pts, b_pts = (110 + i, 100) if i < 6 else (100, 110 + i)
        if i % 2 == 0:
            rows.append(_game(str(i), date(2022, 1, 1) + timedelta(days=2 * i), 1, 'A', 'B', a_pts, b_pts))
        else:
            rows.append(_game(str(i), date(2022, 1, 1) + timedelta(days=2 * i), 1, 'B', 'A', b_pts, a_pts))
    return pl.DataFrame(rows)


def _team_games(games: pl.DataFrame, engineer: FeatureEngineer = None) -> pl.DataFrame:
    engineer = engineer or _engineer()
    team_games = engineer.create_team_game_features(games)
    team_games = engineer.create_rolling_features(team_games)
    team_games = engineer.add_rest_days(team_games)
    return engineer.add_season_trends(team_games)


def _team(team_games: pl.DataFrame, team: str) -> pl.DataFrame:
    return team_games.filter(pl.col('team_name') == team).sort('game_date')


def test_season_win_pct_uses_only_earlier_games():
    a = _team(_team_games(_one_team_season()), 'A')
    win_pct = a['season_win_pct'].to_list()

    assert win_pct[0] is None
    assert win_pct[1:7] == pytest.approx([1.0] * 6)
    assert win_pct[7:] == pytest.approx([6 / 7, 6 / 8, 6 / 9, 6 / 10, 6 / 11])


def test_season_point_averages_use_only_earlier_games():
    a = _team(_team_games(_one_team_season()), 'A')
    pts_for = a['pts_for'].to_list()
    pts_against = a['pts_against'].to_list()

    for k in range(1, 12):
        assert a['season_avg_pts'][k] == pytest.approx(np.mean(pts_for[:k]))
        assert a['season_avg_pts_allowed'][k] == pytest.approx(np.mean(pts_against[:k]))
    assert a['season_avg_pts'][0] is None


def test_games_played_is_a_running_count():
    team_games = _team_games(_random_league())

    for team in TEAMS:
        played = _team(team_games, team)['games_played'].to_list()
        assert played == list(range(len(played)))


def test_minimum_games_filter_drops_each_teams_first_games():
    engineer = _engineer(min_games=3)
    features = engineer.prepare_final_features(_team_games(_random_league(), engineer))
    team_games = _team_games(_random_league(), engineer)

    for team in TEAMS:
        all_dates = _team(team_games, team)['game_date'].to_list()
        kept_dates = features.filter(pl.col('team_name') == team).sort('game_date')['game_date'].to_list()
        assert kept_dates == all_dates[3:]


def test_rest_days_restart_each_season():
    team_games = _team_games(_random_league())

    for team in TEAMS:
        rows = _team(team_games, team)
        seasons = rows['season_id'].to_list()
        dates = rows['game_date'].to_list()
        rest = rows['rest_days'].to_list()
        for i in range(len(rows)):
            if i == 0 or seasons[i] != seasons[i - 1]:
                assert rest[i] == 2  # default for a season's first game, never the off-season gap
            else:
                assert rest[i] == (dates[i] - dates[i - 1]).days
        assert max(rest) < 30


@pytest.mark.parametrize("cutoff_day", [5, 20, 30])
def test_features_do_not_change_when_later_results_change(cutoff_day):
    """Point-in-time check: rewriting every result after a cutoff date must not
    change any feature on or before that date."""
    games = _random_league(seed=1)
    dates = sorted(games['game_date'].unique().to_list())
    cutoff = dates[cutoff_day]

    later = pl.col('game_date') > cutoff
    rewritten = games.with_columns([
        pl.when(later).then(pl.col('pts_away') + 40).otherwise(pl.col('pts_home')).alias('pts_home'),
        pl.when(later).then(pl.col('pts_home')).otherwise(pl.col('pts_away')).alias('pts_away'),
    ]).with_columns([
        (pl.col('pts_home') > pl.col('pts_away')).alias('home_win'),
        (pl.col('pts_away') > pl.col('pts_home')).alias('away_win'),
    ])
    assert (games.filter(later)['home_win'] != rewritten.filter(later)['home_win']).any()

    engineer = _engineer()
    original = engineer.prepare_final_features(_team_games(games, engineer))
    changed = engineer.prepare_final_features(_team_games(rewritten, engineer))

    feature_columns = [c for c in original.columns if c != 'target_win']
    key = ['game_id', 'team_name']
    before = original.filter(pl.col('game_date') <= cutoff).select(feature_columns).sort(key)
    after = changed.filter(pl.col('game_date') <= cutoff).select(feature_columns).sort(key)

    assert before.height > 0
    assert before.equals(after), "a feature used results from games after the cutoff"


def test_training_uses_every_games_file_from_min_season(tmp_path):
    """Old seasons are dropped from training but still feed the first kept games' history."""
    games = _random_league(seed=3).with_columns(pl.col('game_date').cast(pl.Utf8))
    games.filter(pl.col('season_id') == 22022).write_csv(tmp_path / 'games_2022_2023.csv')
    games.filter(pl.col('season_id') == 22023).write_csv(tmp_path / 'games_live_2023_24.csv')

    engineer = _engineer(min_games=3, lookback=3)
    engineer.data_paths = {'output': tmp_path}
    features = engineer.build_features(str(tmp_path / 'features.parquet'), min_season=2023)

    assert features['game_date'].min() >= date(2023, 8, 1)
    assert features['game_id'].n_unique() == games.filter(pl.col('season_id') == 22023).height
    # The first 2023-24 games carry rolling stats from 2022-23 games.
    first = features.sort('game_date').head(4)
    assert first['avg_pts_last_3'].is_not_null().all()
    assert first['season_win_pct'].is_null().all()  # season stats restart

    everything = engineer.build_features(str(tmp_path / 'all.parquet'), min_season=2015)
    assert everything['game_date'].min() < date(2023, 1, 1)
