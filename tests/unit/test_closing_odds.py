"""
Closing moneylines from ESPN's pre-game prices, saved on open bets for CLV.
No network access: the scoreboard is a fake.
"""

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from ingest.closing_odds import american_to_decimal, scoreboard_moneylines, snapshot_closing_odds  # noqa: E402
from tracking.bet_log import (  # noqa: E402
    load_bet_log, performance_report, record_closing_odds, record_recommendations, settle_results,
)

DAY = date(2026, 12, 31)
BEFORE = pd.Timestamp('2026-12-31T17:00:00Z')


def _event(event_id, home, away, start, home_ml, away_ml, state='pre', providers=None):
    odds = providers if providers is not None else [
        {'provider': {'name': 'DraftKings'},
         'moneyline': {'home': {'close': {'odds': home_ml}}, 'away': {'close': {'odds': away_ml}}}}]
    return {
        'id': event_id, 'date': start, 'status': {'type': {'state': state}},
        'competitions': [{'competitors': [
            {'homeAway': 'home', 'team': {'abbreviation': home}},
            {'homeAway': 'away', 'team': {'abbreviation': away}},
        ], 'odds': odds}],
    }


BOARD = {'events': [
    _event('e1', 'CHA', 'SA', '2026-12-31T18:00Z', '+289', '-360'),
    _event('e2', 'ATL', 'MIL', '2026-12-31T20:00Z', '-407', '+320'),
    _event('e3', 'NO', 'LAL', '2026-12-31T16:00Z', '+150', '-170', state='in'),   # under way
    _event('e4', 'MIN', 'DEN', '2026-12-31T21:00Z', None, None, providers=[]),    # no prices
]}


@pytest.mark.parametrize("price, decimal", [
    ('+289', 3.89), ('-407', 1 + 100 / 407), ('+100', 2.0), ('-100', 2.0), ('EVEN', 2.0),
    (None, None), ('', None), ('abc', None), ('+50', None),
])
def test_american_to_decimal(price, decimal):
    assert american_to_decimal(price) == (pytest.approx(decimal) if decimal else None)


def test_only_games_not_yet_started_with_both_prices():
    lines = scoreboard_moneylines(BOARD, DAY, now=BEFORE)

    assert lines['game_id'].tolist() == ['e1', 'e2']
    first = lines.iloc[0]
    assert (first['home_team'], first['away_team']) == ('CHA', 'SAS')  # NBA codes
    assert first['home_odds'] == pytest.approx(3.89) and first['bookmaker'] == 'draftkings'


def test_a_game_past_its_start_time_is_skipped_even_if_still_listed_pre():
    lines = scoreboard_moneylines(BOARD, DAY, now=pd.Timestamp('2026-12-31T19:00:00Z'))
    assert lines['game_id'].tolist() == ['e2']


def test_first_provider_with_both_sides_is_used():
    board = {'events': [_event('e1', 'CHA', 'SA', '2026-12-31T18:00Z', None, None, providers=[
        {'provider': {'name': 'BookA'}, 'moneyline': {'home': {'close': {'odds': '+200'}}}},
        {'provider': {'name': 'BookB'},
         'moneyline': {'home': {'close': {'odds': '+250'}}, 'away': {'close': {'odds': '-300'}}}},
    ])]}
    line = scoreboard_moneylines(board, DAY, now=BEFORE).iloc[0]
    assert line['bookmaker'] == 'bookb' and line['home_odds'] == pytest.approx(3.5)


def _log(db, **overrides):
    bets = pd.DataFrame({
        'game_id': ['nba1', 'nba2'], 'game_date': [DAY, DAY],
        'home_team': ['CHA', 'ATL'], 'away_team': ['SAS', 'MIL'],
        'best_bet_team': ['CHA', 'MIL'], 'best_bet_prob': [0.3, 0.3],
        'best_bet_odds': [4.0, 4.0], 'best_bet_edge': [0.05, 0.05],
        'recommended_bet': [True, True], 'stake_amount': [10.0, 10.0],
    })
    for column, values in overrides.items():
        bets[column] = values
    record_recommendations(bets, {'model_sha256': 'abc', 'created_at': 'now'}, db_path=db)


def test_snapshot_saves_each_bets_side_and_later_snapshots_overwrite(tmp_path):
    db = tmp_path / 'p.db'
    _log(db)

    assert snapshot_closing_odds(DAY, db_path=db, fetch=lambda d: BOARD, now=BEFORE) == 2
    later = {'events': [_event('e1', 'CHA', 'SA', '2026-12-31T18:00Z', '+300', '-380')]}
    assert snapshot_closing_odds(DAY, db_path=db, fetch=lambda d: later,
                                 now=pd.Timestamp('2026-12-31T17:55:00Z')) == 1

    log = load_bet_log(db).set_index('game_id')
    assert log.loc['nba1', 'closing_odds'] == pytest.approx(4.0)        # CHA, last pre-game price
    assert log.loc['nba1', 'closing_odds_at'].startswith('2026-12-31T17:55')
    assert log.loc['nba2', 'closing_odds'] == pytest.approx(4.2)        # MIL is the away side


def test_settling_keeps_the_saved_close_and_reports_clv(tmp_path):
    db = tmp_path / 'p.db'
    _log(db)
    snapshot_closing_odds(DAY, db_path=db, fetch=lambda d: BOARD, now=BEFORE)

    results = pd.DataFrame({'game_id': ['x1', 'x2'], 'game_date': [DAY, DAY], 'home_team': ['CHA', 'ATL'],
                            'away_team': ['SAS', 'MIL'], 'winner': ['SAS', 'ATL']})
    assert settle_results(results, db_path=db) == 2

    log = load_bet_log(db).set_index('game_id')
    assert log.loc['nba1', 'closing_odds'] == pytest.approx(3.89)
    summary = performance_report(db_path=db)['summary'].iloc[0]
    assert summary['clv_bets'] == 2
    assert summary['mean_clv'] == pytest.approx(((4.0 / 3.89 - 1) + (4.0 / 4.2 - 1)) / 2)


def test_settled_bets_are_not_given_closing_odds(tmp_path):
    db = tmp_path / 'p.db'
    _log(db)
    settle_results(pd.DataFrame({'game_id': ['nba1'], 'winner': ['CHA']}), db_path=db)

    lines = scoreboard_moneylines(BOARD, DAY, now=BEFORE)
    assert record_closing_odds(lines, db_path=db, now=BEFORE) == 1
    assert pd.isna(load_bet_log(db).set_index('game_id').loc['nba1', 'closing_odds'])


def test_old_logs_gain_the_closing_odds_at_column(tmp_path):
    db = tmp_path / 'old.db'
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE bet_log (id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT NOT NULL, "
                           "game_date TEXT, home_team TEXT, away_team TEXT, team TEXT NOT NULL, "
                           "model_version TEXT NOT NULL, model_prob REAL NOT NULL, odds_taken REAL NOT NULL, "
                           "odds_bookmaker TEXT, odds_timestamp TEXT, stake REAL NOT NULL, expected_value REAL, "
                           "recorded_at TEXT NOT NULL, won INTEGER, profit REAL, closing_odds REAL, "
                           "settled_at TEXT, UNIQUE (game_id, team, model_version))")
    _log(db)
    assert 'closing_odds_at' in load_bet_log(db).columns
    assert snapshot_closing_odds(DAY, db_path=db, fetch=lambda d: BOARD, now=BEFORE) == 2
