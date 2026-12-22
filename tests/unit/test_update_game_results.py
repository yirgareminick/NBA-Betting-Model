"""
Completed-game history updates and bet settlement from the NBA team game log.

The stats.nba.com fetch is replaced by a fake, so no network access is needed.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from features.build_features import FeatureEngineer  # noqa: E402
from ingest.update_game_results import (  # noqa: E402
    season_for, team_log_to_games, update_game_history, update_results_and_settle, winners,
)
from tracking.bet_log import load_bet_log, record_recommendations  # noqa: E402


def _team_row(game_id, day, team, opponent, home, pts, won):
    return {
        'SEASON_ID': '22025', 'TEAM_ID': hash(team) % 1000, 'TEAM_ABBREVIATION': team,
        'TEAM_NAME': f'{team} Team', 'GAME_ID': game_id, 'GAME_DATE': day,
        'MATCHUP': f'{team} vs. {opponent}' if home else f'{team} @ {opponent}',
        'WL': 'W' if won else 'L', 'MIN': 240, 'FGM': 40, 'FGA': 85, 'FG_PCT': 0.47,
        'FG3M': 12, 'FG3A': 33, 'FG3_PCT': 0.364, 'FTM': 18, 'FTA': 22, 'FT_PCT': 0.818,
        'OREB': 10, 'DREB': 34, 'REB': 44, 'AST': 25, 'STL': 7, 'BLK': 5, 'TOV': 13, 'PF': 19,
        'PTS': pts, 'PLUS_MINUS': 0, 'VIDEO_AVAILABLE': 1,
    }


def _game(game_id, day, home, away, home_pts, away_pts):
    return [
        _team_row(game_id, day, home, away, True, home_pts, home_pts > away_pts),
        _team_row(game_id, day, away, home, False, away_pts, away_pts > home_pts),
    ]


LOG = pd.DataFrame(
    _game('0022500101', '2026-01-07', 'BOS', 'NYK', 112, 104)
    + _game('0022500102', '2026-01-08', 'LAL', 'GSW', 99, 108)
    + _game('0022500103', '2026-01-09', 'MIA', 'BOS', 120, 101)
)


def _fake_fetch(log=LOG, calls=None):
    def fetch(season, date_to, season_type):
        if calls is not None:
            calls.append((season, date_to, season_type))
        return log if season_type == 'Regular Season' else log.iloc[0:0]
    return fetch


@pytest.mark.parametrize("day, season", [
    (date(2025, 10, 21), '2025-26'), (date(2026, 1, 10), '2025-26'),
    (date(2026, 6, 15), '2025-26'), (date(2026, 10, 20), '2026-27'),
])
def test_season_for(day, season):
    assert season_for(day) == season


def test_team_rows_pair_into_home_and_away_games():
    games = team_log_to_games(LOG)

    assert games['game_id'].tolist() == ['0022500101', '0022500102', '0022500103']
    first = games.iloc[0]
    assert (first['team_abbreviation_home'], first['team_abbreviation_away']) == ('BOS', 'NYK')
    assert (first['pts_home'], first['pts_away']) == (112, 104)
    assert bool(first['home_win']) and not bool(first['away_win'])
    assert first['season_id'] == 22025 and first['game_date'] == date(2026, 1, 7)
    assert not bool(games.iloc[1]['home_win'])


def test_incomplete_games_are_dropped():
    log = pd.concat([LOG, pd.DataFrame([_team_row('0022500104', '2026-01-09', 'PHX', 'DEN', True, 50, False)])])
    assert '0022500104' not in team_log_to_games(log)['game_id'].tolist()


def test_winners():
    assert winners(team_log_to_games(LOG))['winner'].tolist() == ['BOS', 'GSW', 'MIA']


def test_history_file_feeds_live_features(tmp_path):
    calls = []
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=_fake_fetch(calls=calls))

    assert update['new_games'] == 3 and update['last_game_date'] == date(2026, 1, 9)
    assert update['path'].name == 'games_live_2025_26.csv'
    assert {c[2] for c in calls} == {'Regular Season', 'Playoffs'}
    assert all(c[:2] == ('2025-26', date(2026, 1, 9)) for c in calls)

    engineer = FeatureEngineer()
    history = engineer.load_game_history([update['path']])
    assert history.height == 3 and history['game_date'].dtype == pl.Date
    matchup = engineer.matchup_features(history, 'BOS', 'MIA', date(2026, 1, 11))
    assert matchup['home_as_of'] == date(2026, 1, 9)
    assert matchup['home']['games_played'] == 2


def test_rerun_adds_only_new_games_and_keeps_old_ones(tmp_path):
    update_game_history(tmp_path, date(2026, 1, 8), fetch=_fake_fetch(LOG.iloc[:4]))
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=_fake_fetch(LOG.iloc[2:]))

    assert update['new_games'] == 1
    stored = pd.read_csv(update['path'], dtype={'game_id': str})
    assert stored['game_id'].tolist() == ['0022500101', '0022500102', '0022500103']


def test_games_after_the_cutoff_are_not_written(tmp_path):
    update = update_game_history(tmp_path, date(2026, 1, 8), fetch=_fake_fetch())
    assert update['last_game_date'] == date(2026, 1, 8)
    assert '0022500103' not in update['games']['game_id'].tolist()


def test_live_file_wins_over_older_files(tmp_path):
    stale = team_log_to_games(LOG).assign(pts_home=1, pts_away=0)
    stale.to_csv(tmp_path / 'games_2022_2023.csv', index=False)
    update_game_history(tmp_path, date(2026, 1, 9), fetch=_fake_fetch())

    history = FeatureEngineer().load_game_history(sorted(tmp_path.glob('games_*.csv')))
    assert history.height == 3
    assert history.filter(pl.col('game_id') == '0022500101')['pts_home'][0] == 112


def test_fetch_failure_propagates(tmp_path):
    def broken(*_):
        raise ConnectionError("stats.nba.com timed out")
    with pytest.raises(ConnectionError):
        update_game_history(tmp_path, date(2026, 1, 9), fetch=broken)
    assert not list(tmp_path.glob('*.csv'))


def test_update_settles_logged_bets_with_games_before_target(tmp_path):
    db = tmp_path / 'performance.db'
    bets = pd.DataFrame({
        'game_id': ['0022500102', '0022500103', '0022500999'],
        'game_date': [date(2026, 1, 8), date(2026, 1, 9), date(2026, 1, 10)],
        'home_team': ['LAL', 'MIA', 'PHX'], 'away_team': ['GSW', 'BOS', 'DEN'],
        'best_bet_team': ['LAL', 'MIA', 'PHX'], 'best_bet_prob': [0.6, 0.55, 0.6],
        'best_bet_odds': [2.0, 2.0, 2.0], 'best_bet_edge': [0.1, 0.05, 0.1],
        'recommended_bet': [True] * 3, 'stake_amount': [100.0, 50.0, 80.0],
    })
    record_recommendations(bets, {'model_checksum': 'abc', 'created_at': 'now'}, db_path=db)

    result = update_results_and_settle(tmp_path / 'processed', date(2026, 1, 10),
                                       fetch=_fake_fetch(), db_path=db)

    assert result['bets_settled'] == 2 and result['new_games'] == 3
    log = load_bet_log(db).set_index('game_id')
    assert log.loc['0022500102', 'won'] == 0 and log.loc['0022500102', 'profit'] == -100
    assert log.loc['0022500103', 'won'] == 1 and log.loc['0022500103', 'profit'] == 50
    assert pd.isna(log.loc['0022500999', 'won'])
