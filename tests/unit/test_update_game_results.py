"""
Completed-game history updates and bet settlement from ESPN's NBA scoreboard.

The scoreboard fetch is replaced by a fake, so no network access is needed.
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from features.build_features import FeatureEngineer  # noqa: E402
from ingest import update_game_results as ugr  # noqa: E402
from ingest.update_game_results import (  # noqa: E402
    fetch_scoreboard, scoreboard_to_games, season_for, season_start, update_game_history,
    update_results_and_settle, winners,
)
from tracking.bet_log import load_bet_log, record_recommendations, settle_results  # noqa: E402

NAMES = {'BOS': 'Boston Celtics', 'NY': 'New York Knicks', 'LAL': 'Los Angeles Lakers',
         'GS': 'Golden State Warriors', 'MIA': 'Miami Heat', 'PHX': 'Phoenix Suns',
         'DEN': 'Denver Nuggets', 'WSH': 'Washington Wizards', 'EAST': 'Eastern Conf All-Stars',
         'WEST': 'Western Conf All-Stars'}


def _event(event_id, home, away, home_pts, away_pts, completed=True, season_type=2, year=2026):
    def side(code, where, pts):
        return {'homeAway': where, 'score': str(pts),
                'team': {'id': str(len(code)), 'abbreviation': code, 'displayName': NAMES[code]}}
    return {
        'id': event_id,
        'season': {'year': year, 'type': season_type},
        'status': {'type': {'completed': completed, 'name': 'STATUS_FINAL' if completed else 'STATUS_SCHEDULED'}},
        'competitions': [{'competitors': [side(home, 'home', home_pts), side(away, 'away', away_pts)]}],
    }


DAYS = {
    date(2026, 1, 7): [_event('401001', 'BOS', 'NY', 112, 104)],
    date(2026, 1, 8): [_event('401002', 'LAL', 'GS', 99, 108)],
    date(2026, 1, 9): [_event('401003', 'MIA', 'BOS', 120, 101)],
}


class _FakeESPN:
    def __init__(self, days=DAYS):
        self.days, self.calls = days, []

    def __call__(self, day):
        self.calls.append(day)
        return {'events': self.days.get(day, [])}


@pytest.fixture(autouse=True)
def _season_starts_near_test_games(monkeypatch):
    """Keep backfills short: the test 'season' starts on 2026-01-05."""
    monkeypatch.setattr(ugr, 'season_start', lambda day: date(2026, 1, 5))


@pytest.mark.parametrize("day, season", [
    (date(2025, 10, 21), '2025-26'), (date(2026, 1, 10), '2025-26'),
    (date(2026, 6, 15), '2025-26'), (date(2026, 10, 20), '2026-27'),
])
def test_season_for(day, season):
    assert season_for(day) == season


def test_season_start():
    assert season_start(date(2026, 12, 23)) == date(2026, 10, 1)
    assert season_start(date(2027, 3, 1)) == date(2026, 10, 1)


def test_final_games_become_one_row_each_with_nba_codes():
    games = scoreboard_to_games({'events': DAYS[date(2026, 1, 8)]}, date(2026, 1, 8))

    game = games.iloc[0]
    assert game['game_id'] == '401002' and game['game_date'] == date(2026, 1, 8)
    assert (game['team_abbreviation_home'], game['team_abbreviation_away']) == ('LAL', 'GSW')
    assert (game['team_name_home'], game['team_name_away']) == ('Los Angeles Lakers', 'Golden State Warriors')
    assert (game['pts_home'], game['pts_away']) == (99, 108)
    assert not bool(game['home_win']) and bool(game['away_win'])
    assert game['season_id'] == 22025  # ESPN 2026 season = 2025-26
    assert pd.isna(game['fg_pct_home'])


@pytest.mark.parametrize("event, kept, season_id", [
    (_event('1', 'PHX', 'DEN', 0, 0, completed=False), False, None),          # not finished
    (_event('2', 'PHX', 'DEN', 100, 90, season_type=1), False, None),         # preseason
    (_event('3', 'EAST', 'WEST', 180, 170), False, None),                     # All-Star
    (_event('4', 'PHX', 'DEN', 110, 100, season_type=5), True, 52025),        # play-in
    (_event('5', 'PHX', 'DEN', 110, 100, season_type=3), True, 42025),        # playoffs
    (_event('6', 'WSH', 'NY', 110, 100), True, 22025),                        # aliases
])
def test_only_completed_nba_games_are_kept(event, kept, season_id):
    games = scoreboard_to_games({'events': [event]}, date(2026, 4, 20))
    assert (event['id'] in games['game_id'].tolist()) is kept
    if kept:
        assert games.loc[0, 'season_id'] == season_id
        assert {games.loc[0, 'team_abbreviation_home'], games.loc[0, 'team_abbreviation_away']} <= ugr.NBA_TEAMS


def test_empty_scoreboard():
    assert scoreboard_to_games({'events': []}, date(2026, 1, 1)).empty


def test_winners():
    games = pd.concat([scoreboard_to_games({'events': e}, d) for d, e in DAYS.items()])
    assert winners(games)['winner'].tolist() == ['BOS', 'GSW', 'MIA']


def test_first_run_reads_every_day_of_the_season(tmp_path):
    espn = _FakeESPN()
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=espn, pause=0)

    assert espn.calls == [date(2026, 1, 5) + timedelta(days=i) for i in range(5)]
    assert update['new_games'] == 3 and update['last_game_date'] == date(2026, 1, 9)
    assert update['path'].name == 'games_live_2025_26.csv'


def test_later_runs_read_only_recent_days_and_keep_old_games(tmp_path):
    update_game_history(tmp_path, date(2026, 1, 8), fetch=_FakeESPN(), pause=0)
    espn = _FakeESPN()
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=espn, pause=0)

    assert espn.calls == [date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8), date(2026, 1, 9)]
    assert update['new_games'] == 1
    stored = pd.read_csv(update['path'], dtype={'game_id': str})
    assert stored['game_id'].tolist() == ['401001', '401002', '401003']


def test_history_file_feeds_live_features(tmp_path):
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=_FakeESPN(), pause=0)

    engineer = FeatureEngineer()
    history = engineer.load_game_history([update['path']])
    assert history.height == 3 and history['game_date'].dtype == pl.Date
    matchup = engineer.matchup_features(history, 'BOS', 'GSW', date(2026, 1, 11))
    assert matchup['home_as_of'] == date(2026, 1, 9) and matchup['away_as_of'] == date(2026, 1, 8)
    assert matchup['home']['games_played'] == 2


def test_live_file_wins_over_older_files(tmp_path):
    stale = scoreboard_to_games({'events': DAYS[date(2026, 1, 7)]}, date(2026, 1, 7)).assign(pts_home=1, pts_away=0)
    stale.to_csv(tmp_path / 'games_2022_2023.csv', index=False)
    update_game_history(tmp_path, date(2026, 1, 9), fetch=_FakeESPN(), pause=0)

    history = FeatureEngineer().load_game_history(sorted(tmp_path.glob('games_*.csv')))
    assert history.height == 3
    assert history.filter(pl.col('game_id') == '401001')['pts_home'][0] == 112


def test_a_failed_day_saves_nothing(tmp_path):
    def flaky(day):
        if day == date(2026, 1, 8):
            raise ConnectionError("site.api.espn.com timed out")
        return _FakeESPN()(day)

    with pytest.raises(ConnectionError):
        update_game_history(tmp_path, date(2026, 1, 9), fetch=flaky, pause=0)
    assert not list(tmp_path.glob('*.csv'))


class _Response:
    def __init__(self, status, body=None):
        self.status_code, self.body = status, body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return self.body


class _Session:
    def __init__(self, response):
        self.response, self.calls = response, []

    def get(self, url, params, timeout):
        self.calls.append(params)
        return self.response


def test_fetch_scoreboard_asks_for_one_day():
    session = _Session(_Response(200, {'events': []}))
    assert fetch_scoreboard(date(2026, 12, 22), session=session) == {'events': []}
    assert session.calls[0]['dates'] == '20261222'


@pytest.mark.parametrize("response", [_Response(400), _Response(200, {'code': 400})])
def test_fetch_scoreboard_errors_are_raised(response):
    with pytest.raises(Exception):
        fetch_scoreboard(date(2026, 12, 22), session=_Session(response))


def _bets(**overrides):
    bets = pd.DataFrame({
        'game_id': ['401002', '401003', '401999'],
        'game_date': [date(2026, 1, 8), date(2026, 1, 9), date(2026, 1, 10)],
        'home_team': ['LAL', 'MIA', 'PHX'], 'away_team': ['GSW', 'BOS', 'DEN'],
        'best_bet_team': ['LAL', 'MIA', 'PHX'], 'best_bet_prob': [0.6, 0.55, 0.6],
        'best_bet_odds': [2.0, 2.0, 2.0], 'best_bet_edge': [0.1, 0.05, 0.1],
        'recommended_bet': [True] * 3, 'stake_amount': [100.0, 50.0, 80.0],
    })
    for column, values in overrides.items():
        bets[column] = values
    return bets


def test_update_settles_logged_bets_with_games_before_target(tmp_path):
    db = tmp_path / 'performance.db'
    record_recommendations(_bets(), {'model_sha256': 'abc', 'created_at': 'now'}, db_path=db)

    result = update_results_and_settle(tmp_path / 'processed', date(2026, 1, 10), fetch=_FakeESPN(), db_path=db)

    assert result['bets_settled'] == 2 and result['new_games'] == 3
    log = load_bet_log(db).set_index('game_id')
    assert log.loc['401002', 'won'] == 0 and log.loc['401002', 'profit'] == -100
    assert log.loc['401003', 'won'] == 1 and log.loc['401003', 'profit'] == 50
    assert pd.isna(log.loc['401999', 'won'])


def test_bets_logged_under_another_id_and_team_codes_settle_by_date_and_teams(tmp_path):
    """A bet logged from the NBA scoreboard (NBA id, ESPN-style 'GS') settles from ESPN results."""
    db = tmp_path / 'performance.db'
    bets = _bets(game_id=['0022500102', '0022500103', '0022500999'],
                 away_team=['GS', 'BOS', 'DEN'], best_bet_team=['GS', 'MIA', 'PHX'])
    record_recommendations(bets, {'model_sha256': 'abc', 'created_at': 'now'}, db_path=db)

    games = pd.concat([scoreboard_to_games({'events': e}, d) for d, e in DAYS.items()])
    assert settle_results(winners(games), db_path=db) == 2

    log = load_bet_log(db).set_index('game_id')
    assert log.loc['0022500102', 'won'] == 1 and log.loc['0022500102', 'profit'] == 100
    assert log.loc['0022500103', 'won'] == 1
    assert pd.isna(log.loc['0022500999', 'won'])


def test_date_and_team_match_needs_the_same_matchup(tmp_path):
    db = tmp_path / 'performance.db'
    record_recommendations(_bets(game_id=['x1', 'x2', 'x3'], home_team=['GSW', 'BOS', 'PHX'],
                                 away_team=['LAL', 'MIA', 'DEN'], best_bet_team=['GSW', 'BOS', 'PHX']),
                           {'model_sha256': 'abc', 'created_at': 'now'}, db_path=db)
    games = pd.concat([scoreboard_to_games({'events': e}, d) for d, e in DAYS.items()])
    assert settle_results(winners(games), db_path=db) == 0  # home and away reversed


def test_backfill_stores_each_season_in_its_own_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ugr, 'season_start', lambda day: date(int(season_for(day)[:4]), 10, 1))
    days = {date(2023, 10, 24): [_event('a', 'BOS', 'NY', 110, 100, year=2024)],
            date(2024, 6, 17): [_event('b', 'BOS', 'MIA', 106, 88, season_type=3, year=2024)],
            date(2024, 10, 22): [_event('c', 'LAL', 'GS', 99, 108, year=2025)]}
    espn = _FakeESPN(days)

    updates = ugr.backfill_seasons(tmp_path, 2023, through=date(2024, 10, 23), fetch=espn, pause=0)

    assert list(updates) == ['2023-24', '2024-25']
    assert updates['2023-24']['games']['game_id'].tolist() == ['a', 'b']
    assert updates['2023-24']['games']['season_id'].tolist() == [22023, 42023]
    assert updates['2024-25']['games']['game_id'].tolist() == ['c']
    assert sorted(p.name for p in tmp_path.glob('*.csv')) == ['games_live_2023_24.csv', 'games_live_2024_25.csv']
    assert min(espn.calls) == date(2023, 10, 1) and max(espn.calls) == date(2024, 10, 23)
    assert date(2024, 7, 15) not in espn.calls  # off-season is skipped


def test_backfill_rejects_a_future_season(tmp_path):
    with pytest.raises(ValueError):
        ugr.backfill_seasons(tmp_path, 2030, through=date(2026, 12, 1), fetch=_FakeESPN(), pause=0)
