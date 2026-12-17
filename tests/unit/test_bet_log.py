"""
Tests for the bet log: recording, settlement and the ROI/CLV/calibration report.

Every test uses its own temporary SQLite database.
"""

import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))
sys.path.append(str(Path(__file__).parent.parent.parent))

from tracking.bet_log import (  # noqa: E402
    load_bet_log,
    model_version,
    performance_report,
    record_recommendations,
    settle_results,
)

METADATA = {'model_sha256': 'a' * 64, 'created_at': '2026-12-01T10:00:00'}


def _bets():
    """Three recommended bets (two in January, one in February) and one skipped game."""
    return pd.DataFrame({
        'game_id': ['g1', 'g2', 'g3', 'g4'],
        'game_date': ['2026-01-10', '2026-01-11', '2026-02-01', '2026-02-02'],
        'home_team': ['GSW', 'LAL', 'NYK', 'DEN'],
        'away_team': ['BOS', 'MIA', 'CHI', 'PHX'],
        'best_bet_team': ['GSW', 'MIA', 'NYK', 'DEN'],
        'best_bet_prob': [0.60, 0.55, 0.70, 0.65],
        'best_bet_odds': [2.00, 2.20, 1.60, 1.90],
        'odds_bookmaker': ['draftkings', 'fanduel', 'draftkings', 'draftkings'],
        'odds_timestamp': pd.to_datetime(['2026-01-10T17:55:00Z'] * 4),
        'stake_amount': [100.0, 50.0, 200.0, 0.0],
        'expected_value': [20.0, 5.5, 24.0, 0.0],
        'recommended_bet': [True, True, True, False],
    })


def _results():
    return pd.DataFrame({
        'game_id': ['g1', 'g2', 'g3'],
        'winner': ['GSW', 'LAL', 'NYK'],
        'home_closing_odds': [1.90, 1.80, 1.50],
        'away_closing_odds': [2.00, 2.10, 2.60],
    })


@pytest.fixture
def db(tmp_path):
    return tmp_path / "performance.db"


def test_records_only_recommended_bets_with_details(db):
    assert record_recommendations(_bets(), METADATA, db_path=db) == 3

    log = load_bet_log(db).set_index('game_id')
    assert list(log.index) == ['g1', 'g2', 'g3']
    g1 = log.loc['g1']
    assert g1['team'] == 'GSW' and g1['model_prob'] == 0.60 and g1['odds_taken'] == 2.00
    assert g1['stake'] == 100.0 and g1['odds_bookmaker'] == 'draftkings'
    assert g1['odds_timestamp'].startswith('2026-01-10T17:55:00')
    assert g1['model_version'] == model_version(METADATA) == 'aaaaaaaaaaaa@2026-12-01T10:00:00'
    assert log['won'].isna().all()


def test_recording_twice_does_not_duplicate(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    assert record_recommendations(_bets(), METADATA, db_path=db) == 0
    assert len(load_bet_log(db)) == 3

    # A different model version is a different recommendation.
    assert record_recommendations(_bets(), {**METADATA, 'model_sha256': 'b' * 64}, db_path=db) == 3


def test_nothing_recorded_without_recommendations(db):
    bets = _bets()
    bets['recommended_bet'] = False
    assert record_recommendations(bets, METADATA, db_path=db) == 0
    assert record_recommendations(pd.DataFrame(), METADATA, db_path=db) == 0


def test_settlement_computes_profit_and_closing_odds(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    assert settle_results(_results(), db_path=db) == 3

    log = load_bet_log(db).set_index('game_id')
    assert log.loc['g1', 'won'] == 1 and log.loc['g1', 'profit'] == pytest.approx(100 * (2.00 - 1))
    assert log.loc['g2', 'won'] == 0 and log.loc['g2', 'profit'] == pytest.approx(-50)
    assert log.loc['g3', 'profit'] == pytest.approx(200 * (1.60 - 1))
    # g1 bet the home side, g2 the away side.
    assert log.loc['g1', 'closing_odds'] == 1.90
    assert log.loc['g2', 'closing_odds'] == 2.10


def test_settlement_leaves_settled_and_unknown_bets_alone(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    settle_results(_results().iloc[[0]], db_path=db)

    # Re-settling g1 with a different winner must not change it.
    assert settle_results(pd.DataFrame({'game_id': ['g1'], 'winner': ['BOS']}), db_path=db) == 0
    # A winner that is not in the game is ignored.
    assert settle_results(pd.DataFrame({'game_id': ['g2'], 'winner': ['XYZ']}), db_path=db) == 0

    log = load_bet_log(db).set_index('game_id')
    assert log.loc['g1', 'won'] == 1
    assert pd.isna(log.loc['g2', 'won']) and pd.isna(log.loc['g3', 'won'])


def test_report_matches_hand_calculation(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    settle_results(_results(), db_path=db)

    summary = performance_report(db_path=db)['summary'].set_index('period')

    jan = summary.loc['2026-01']
    assert jan['bets'] == 2 and jan['unsettled_bets'] == 0
    assert jan['stake'] == pytest.approx(150)
    assert jan['profit'] == pytest.approx(100 - 50)
    assert jan['roi'] == pytest.approx(50 / 150)
    assert jan['win_rate'] == pytest.approx(0.5)
    assert jan['mean_clv'] == pytest.approx(((2.00 / 1.90 - 1) + (2.20 / 2.10 - 1)) / 2)
    assert jan['brier'] == pytest.approx(((0.60 - 1) ** 2 + (0.55 - 0) ** 2) / 2)

    feb = summary.loc['2026-02']
    assert feb['roi'] == pytest.approx(120 / 200)
    assert feb['mean_clv'] == pytest.approx(1.60 / 1.50 - 1)
    assert feb['brier'] == pytest.approx((0.70 - 1) ** 2)


def test_unsettled_bets_are_excluded_from_roi(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    settle_results(_results().iloc[[0]], db_path=db)  # only g1 settled

    summary = performance_report(db_path=db)['summary'].set_index('period')

    jan = summary.loc['2026-01']
    assert jan['bets'] == 1 and jan['unsettled_bets'] == 1
    assert jan['stake'] == pytest.approx(100) and jan['roi'] == pytest.approx(1.0)
    feb = summary.loc['2026-02']
    assert feb['bets'] == 0 and feb['unsettled_bets'] == 1 and np.isnan(feb['roi'])


def test_missing_closing_odds_leave_clv_empty(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    settle_results(_results()[['game_id', 'winner']], db_path=db)

    summary = performance_report(db_path=db)['summary']

    assert summary['mean_clv'].isna().all()
    assert (summary['clv_bets'] == 0).all()


def test_calibration_table_by_probability_bin(db):
    record_recommendations(_bets(), METADATA, db_path=db)
    settle_results(_results(), db_path=db)

    calibration = performance_report(db_path=db)['calibration']
    jan = calibration[calibration['period'] == '2026-01'].set_index('bin')

    assert set(jan.index) == {'0.5-0.6', '0.6-0.7'}
    assert jan.loc['0.5-0.6', 'mean_predicted'] == pytest.approx(0.55)
    assert jan.loc['0.5-0.6', 'observed_win_rate'] == 0.0
    assert jan.loc['0.6-0.7', 'observed_win_rate'] == 1.0
    assert calibration['bets'].sum() == 3


def test_empty_log_report(db):
    report = performance_report(db_path=db)
    assert report['summary'].empty and report['calibration'].empty


def test_bet_log_table_does_not_touch_other_tables(db):
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE predictions (game_id TEXT)")
        connection.execute("INSERT INTO predictions VALUES ('legacy')")

    record_recommendations(_bets(), METADATA, db_path=db)

    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1


def test_pipeline_records_bets_and_reports_logging_failures(tmp_path):
    from scripts.daily_betting_pipeline import DailyBettingPipeline

    pipeline = DailyBettingPipeline(config={'betting': {}})
    pipeline.project_root = tmp_path  # no model metadata here: version is 'unknown'

    with patch('scripts.daily_betting_pipeline.record_recommendations', return_value=3) as record:
        assert pipeline.record_bets(_bets()) == {'bets_logged': 3}
    assert record.call_args.args[1] == {}

    with patch('scripts.daily_betting_pipeline.record_recommendations', side_effect=sqlite3.OperationalError("disk full")):
        result = pipeline.record_bets(_bets())
    assert result['bets_logged'] == 0
    assert 'disk full' in result['bet_logging_error']
