"""
Completed-game history updates and bet settlement from the nba.com schedule.

The nba.com CDN schedule fetch is replaced by a fake, so no network access is needed.
"""

import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from features.build_features import FeatureEngineer  # noqa: E402
from ingest.update_game_results import (  # noqa: E402
    schedule_to_games, season_for, update_game_history, update_results_and_settle, winners,
)
from tracking.bet_log import load_bet_log, record_recommendations  # noqa: E402

CITIES = {'BOS': ('Boston', 'Celtics'), 'NYK': ('New York', 'Knicks'), 'LAL': ('Los Angeles', 'Lakers'),
          'GSW': ('Golden State', 'Warriors'), 'MIA': ('Miami', 'Heat'), 'PHX': ('Phoenix', 'Suns'),
          'DEN': ('Denver', 'Nuggets'), 'LAC': ('LA', 'Clippers')}


def _team(tricode, score):
    city, name = CITIES[tricode]
    return {'teamId': hash(tricode) % 1000, 'teamName': name, 'teamCity': city,
            'teamTricode': tricode, 'score': score}


def _game(game_id, day, home, away, home_pts, away_pts, status=3):
    return {'gameId': game_id, 'gameStatus': status, 'gameDateEst': f'{day}T00:00:00Z',
            'homeTeam': _team(home, home_pts), 'awayTeam': _team(away, away_pts)}


def _schedule(*games):
    days = {}
    for game in games:
        days.setdefault(game['gameDateEst'][:10], []).append(game)
    return {'leagueSchedule': {'seasonYear': '2025-26', 'gameDates': [
        {'gameDate': datetime.strptime(d, '%Y-%m-%d').strftime('%m/%d/%Y 00:00:00'), 'games': g}
        for d, g in sorted(days.items())]}}


GAMES = [
    _game('0022500101', '2026-01-07', 'BOS', 'NYK', 112, 104),
    _game('0022500102', '2026-01-08', 'LAL', 'GSW', 99, 108),
    _game('0022500103', '2026-01-09', 'MIA', 'BOS', 120, 101),
]
SCHEDULE = _schedule(*GAMES)


def _fetch(schedule=SCHEDULE):
    return lambda: schedule


@pytest.mark.parametrize("day, season", [
    (date(2025, 10, 21), '2025-26'), (date(2026, 1, 10), '2025-26'),
    (date(2026, 6, 15), '2025-26'), (date(2026, 10, 20), '2026-27'),
])
def test_season_for(day, season):
    assert season_for(day) == season


def test_final_games_become_one_row_each():
    games = schedule_to_games(SCHEDULE)

    assert games['game_id'].tolist() == ['0022500101', '0022500102', '0022500103']
    first = games.iloc[0]
    assert (first['team_abbreviation_home'], first['team_abbreviation_away']) == ('BOS', 'NYK')
    assert (first['team_name_home'], first['team_name_away']) == ('Boston Celtics', 'New York Knicks')
    assert (first['pts_home'], first['pts_away']) == (112, 104)
    assert bool(first['home_win']) and not bool(first['away_win'])
    assert first['season_id'] == 22025 and first['game_date'] == date(2026, 1, 7)
    assert not bool(games.iloc[1]['home_win'])
    assert pd.isna(first['fg_pct_home'])


@pytest.mark.parametrize("game, kept", [
    (_game('0022500104', '2026-01-09', 'PHX', 'DEN', 0, 0, status=1), False),     # not started
    (_game('0022500105', '2026-01-09', 'PHX', 'DEN', 55, 60, status=2), False),   # in progress
    (_game('0012500001', '2025-10-05', 'PHX', 'DEN', 100, 90), False),            # preseason
    (_game('0032500001', '2026-02-15', 'PHX', 'DEN', 180, 170), False),           # All-Star
    (_game('0062500001', '2025-12-16', 'PHX', 'DEN', 110, 100), False),           # NBA Cup final
    (_game('0052500001', '2026-04-15', 'PHX', 'DEN', 110, 100), True),            # play-in
    (_game('0042500101', '2026-04-20', 'PHX', 'DEN', 110, 100), True),            # playoffs
])
def test_only_completed_counting_games_are_kept(game, kept):
    games = schedule_to_games(_schedule(game))
    assert (game['gameId'] in games['game_id'].tolist()) is kept


def test_playoff_games_get_their_own_season_id():
    games = schedule_to_games(_schedule(_game('0042500101', '2026-04-20', 'PHX', 'DEN', 110, 100)))
    assert games.loc[0, 'season_id'] == 42025


def test_game_date_falls_back_to_the_schedule_day():
    schedule = _schedule(_game('0022500101', '2026-01-07', 'BOS', 'NYK', 112, 104))
    del schedule['leagueSchedule']['gameDates'][0]['games'][0]['gameDateEst']
    assert schedule_to_games(schedule).loc[0, 'game_date'] == date(2026, 1, 7)


def test_empty_schedule():
    assert schedule_to_games({}).empty


def test_winners():
    assert winners(schedule_to_games(SCHEDULE))['winner'].tolist() == ['BOS', 'GSW', 'MIA']


def test_history_file_feeds_live_features(tmp_path):
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=_fetch())

    assert update['new_games'] == 3 and update['last_game_date'] == date(2026, 1, 9)
    assert update['path'].name == 'games_live_2025_26.csv'

    engineer = FeatureEngineer()
    history = engineer.load_game_history([update['path']])
    assert history.height == 3 and history['game_date'].dtype == pl.Date
    matchup = engineer.matchup_features(history, 'BOS', 'MIA', date(2026, 1, 11))
    assert matchup['home_as_of'] == date(2026, 1, 9)
    assert matchup['home']['games_played'] == 2


def test_rerun_adds_only_new_games_and_keeps_old_ones(tmp_path):
    update_game_history(tmp_path, date(2026, 1, 8), fetch=_fetch(_schedule(*GAMES[:2])))
    update = update_game_history(tmp_path, date(2026, 1, 9), fetch=_fetch(_schedule(*GAMES[1:])))

    assert update['new_games'] == 1
    stored = pd.read_csv(update['path'], dtype={'game_id': str})
    assert stored['game_id'].tolist() == ['0022500101', '0022500102', '0022500103']


def test_games_after_the_cutoff_are_not_written(tmp_path):
    update = update_game_history(tmp_path, date(2026, 1, 8), fetch=_fetch())
    assert update['last_game_date'] == date(2026, 1, 8)
    assert '0022500103' not in update['games']['game_id'].tolist()


def test_live_file_wins_over_older_files(tmp_path):
    stale = schedule_to_games(SCHEDULE).assign(pts_home=1, pts_away=0)
    stale.to_csv(tmp_path / 'games_2022_2023.csv', index=False)
    update_game_history(tmp_path, date(2026, 1, 9), fetch=_fetch())

    history = FeatureEngineer().load_game_history(sorted(tmp_path.glob('games_*.csv')))
    assert history.height == 3
    assert history.filter(pl.col('game_id') == '0022500101')['pts_home'][0] == 112


def test_fetch_failure_propagates(tmp_path):
    def broken():
        raise ConnectionError("cdn.nba.com timed out")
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
                                       fetch=_fetch(), db_path=db)

    assert result['bets_settled'] == 2 and result['new_games'] == 3
    log = load_bet_log(db).set_index('game_id')
    assert log.loc['0022500102', 'won'] == 0 and log.loc['0022500102', 'profit'] == -100
    assert log.loc['0022500103', 'won'] == 1 and log.loc['0022500103', 'profit'] == 50
    assert pd.isna(log.loc['0022500999', 'won'])
