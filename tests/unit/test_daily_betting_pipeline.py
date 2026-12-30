"""
Tests that daily pipeline failures are reported distinctly and never look like
a quiet, successful run.

Prediction, betting, report and bet-log calls are mocked, so no model, data or
network access is needed.
"""

import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))
sys.path.append(str(Path(__file__).parent.parent.parent))

from scripts import daily_betting_pipeline as dbp  # noqa: E402

TARGET = date(2026, 1, 10)
MODULE = 'scripts.daily_betting_pipeline'


def _predictions():
    return pd.DataFrame({
        'game_id': ['g1', 'g2'],
        'game_date': [TARGET] * 2,
        'home_team': ['GSW', 'LAL'],
        'away_team': ['BOS', 'MIA'],
        'best_bet_team': ['GSW', 'MIA'],
        'best_bet_prob': [0.62, 0.58],
        'best_bet_odds': [2.0, 2.1],
        'best_bet_edge': [0.12, 0.10],
    })


def _bets():
    bets = _predictions()
    bets['recommended_bet'] = [True, True]
    bets['stake_amount'] = [500.0, 400.0]
    bets['expected_value'] = [120.0, 70.0]
    return bets, {'mean_return': 0.0, 'prob_profit': 0.5}


@pytest.fixture
def pipeline(tmp_path):
    p = dbp.DailyBettingPipeline(config={'betting': {}, 'notifications': {}})
    p.project_root = tmp_path
    return p


@pytest.fixture
def healthy():
    """Every step succeeds; individual tests override one mock to fail it."""
    with patch(f'{MODULE}.predict_daily_games', return_value=_predictions()) as predict, \
            patch(f'{MODULE}.calculate_daily_bets', return_value=_bets()) as bets, \
            patch(f'{MODULE}.generate_daily_report', return_value={'recommended_bets': 2, 'expected_value': 190.0}) as report, \
            patch(f'{MODULE}.record_recommendations', return_value=2) as record, \
            patch(f'{MODULE}.update_results_and_settle',
                  return_value={'new_games': 7, 'last_game_date': date(2026, 1, 9), 'bets_settled': 3}) as results, \
            patch.object(dbp.DailyBettingPipeline, 'retrain_model_if_needed',
                         return_value={'retrained': False, 'required': False, 'error': None}) as retrain:
        yield {'predict': predict, 'bets': bets, 'report': report, 'record': record, 'retrain': retrain,
               'results': results}


def _steps(results):
    return [failure['step'] for failure in results['failed_steps']]


def test_successful_run(pipeline, healthy):
    results = pipeline.run_daily_pipeline(TARGET, notify=True)

    assert results['status'] == 'completed_successfully'
    assert results['failed_steps'] == []
    assert results['recommended_bets'] == 2
    assert results['bets_logged'] == 2


def test_prediction_exception_is_a_failure_not_no_games(pipeline, healthy):
    healthy['predict'].side_effect = RuntimeError("model file corrupt")

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'failed'
    assert results['status'] != 'completed_no_games'
    assert results['failed_step'] == 'predictions'
    assert _steps(results) == ['predictions']
    assert 'model file corrupt' in results['failed_steps'][0]['error']
    healthy['bets'].assert_not_called()


def test_zero_games_without_error_is_no_games(pipeline, healthy):
    healthy['predict'].return_value = pd.DataFrame()

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'completed_no_games'
    assert results['failed_steps'] == []


def test_betting_exception_fails_the_run(pipeline, healthy):
    healthy['bets'].side_effect = KeyError('best_bet_prob')

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'failed'
    assert results['failed_step'] == 'betting'
    assert 'betting' in _steps(results)
    healthy['record'].assert_not_called()


def test_report_failure_completes_with_errors(pipeline, healthy):
    healthy['report'].side_effect = RuntimeError("report template missing")

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['report']
    assert results['recommended_bets'] == 2


def test_bet_logging_failure_completes_with_errors(pipeline, healthy):
    healthy['record'].side_effect = OSError("disk full")

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['bet_logging']


def test_notification_failure_completes_with_errors(pipeline, healthy):
    with patch.object(dbp.DailyBettingPipeline, 'send_notifications', side_effect=ConnectionError("webhook down")):
        results = pipeline.run_daily_pipeline(TARGET, notify=True)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['notifications']


def test_required_retrain_failure_fails_the_run(pipeline, healthy):
    healthy['retrain'].return_value = {'retrained': False, 'required': True, 'error': 'no features file'}

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'failed'
    assert results['failed_step'] == 'retrain'
    healthy['predict'].assert_not_called()


def test_optional_retrain_failure_is_reported(pipeline, healthy):
    healthy['retrain'].return_value = {'retrained': False, 'required': False, 'error': 'training crashed'}

    results = pipeline.run_daily_pipeline(TARGET, retrain=True)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['retrain']


def test_optional_retrain_failure_on_no_game_day_is_not_hidden(pipeline, healthy):
    healthy['retrain'].return_value = {'retrained': False, 'required': False, 'error': 'training crashed'}
    healthy['predict'].return_value = pd.DataFrame()

    results = pipeline.run_daily_pipeline(TARGET, retrain=True)

    assert results['status'] == 'completed_with_errors'


def test_dry_run_skips_logging_and_report(pipeline, healthy):
    results = pipeline.run_daily_pipeline(TARGET, dry_run=True)

    assert results['status'] == 'completed_successfully'
    healthy['record'].assert_not_called()
    healthy['report'].assert_not_called()


def test_retrain_reports_its_own_failure(pipeline):
    """retrain_model_if_needed must not hide a training error as 'not retrained'."""
    with patch('models.train_model.train_model', side_effect=FileNotFoundError("features missing")):
        result = pipeline.retrain_model_if_needed(force_retrain=True)

    assert result['retrained'] is False
    assert result['required'] is True  # tmp_path has no model
    assert 'features missing' in result['error']


@pytest.mark.parametrize("status, exit_code", [
    ('completed_successfully', 0),
    ('completed_no_games', 0),
    ('completed_with_errors', 1),
    ('failed', 1),
])
def test_main_exit_codes(status, exit_code, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['daily_betting_pipeline.py', '--quiet', '--date', '2026-01-10'])
    failed = [] if exit_code == 0 else [{'step': 'predictions', 'error': 'boom'}]
    with patch.object(dbp.DailyBettingPipeline, 'run_daily_pipeline',
                      return_value={'status': status, 'failed_steps': failed}):
        with pytest.raises(SystemExit) as exit_info:
            dbp.main()

    assert exit_info.value.code == exit_code


def test_results_update_runs_before_predictions(pipeline, healthy):
    order = []
    healthy['results'].side_effect = lambda *a, **k: order.append('results') or {
        'new_games': 7, 'last_game_date': date(2026, 1, 9), 'bets_settled': 3}
    healthy['predict'].side_effect = lambda *a, **k: order.append('predict') or _predictions()

    results = pipeline.run_daily_pipeline(TARGET)

    assert order == ['results', 'predict']
    assert healthy['results'].call_args.args[1] == TARGET
    assert results['bets_settled'] == 3 and results['new_games'] == 7
    assert results['status'] == 'completed_successfully'


def test_results_update_failure_is_reported_but_not_fatal(pipeline, healthy):
    healthy['results'].side_effect = ConnectionError("site.api.espn.com timed out")

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['results_update']
    assert 'timed out' in results['failed_steps'][0]['error']
    assert results['recommended_bets'] == 2


def test_dry_run_does_not_touch_results_or_bet_log(pipeline, healthy):
    pipeline.run_daily_pipeline(TARGET, dry_run=True)
    healthy['results'].assert_not_called()


def test_fallback_model_is_reported_not_a_quiet_success(pipeline, healthy):
    predictions = _predictions()
    predictions['model_is_fallback'] = True
    healthy['predict'].return_value = predictions

    results = pipeline.run_daily_pipeline(TARGET)

    assert results['status'] == 'completed_with_errors'
    assert _steps(results) == ['model']
    assert 'retrain' in results['failed_steps'][0]['error']


def test_trained_model_is_not_reported(pipeline, healthy):
    predictions = _predictions()
    predictions['model_is_fallback'] = False
    healthy['predict'].return_value = predictions

    assert pipeline.run_daily_pipeline(TARGET)['status'] == 'completed_successfully'


def test_report_reuses_this_runs_predictions_and_bets(pipeline, healthy):
    """One odds fetch per run: the report describes the bets that were logged."""
    pipeline.run_daily_pipeline(TARGET)

    assert healthy['predict'].call_count == 1
    kwargs = healthy['report'].call_args.kwargs
    assert kwargs['predictions'] is healthy['predict'].return_value
    assert kwargs['betting_recommendations'] is healthy['bets'].return_value[0]


def test_report_given_predictions_does_not_predict_or_resize():
    from predict import daily_report

    bets, _ = _bets()
    with patch.object(daily_report, 'predict_daily_games') as predict, \
            patch('stake.kelly_criterion.calculate_daily_bets') as size:
        report = daily_report.generate_daily_report(TARGET, 1000, predictions=_predictions(),
                                                    betting_recommendations=bets)

    predict.assert_not_called()
    size.assert_not_called()
    assert report['total_games'] == 2
    assert report['recommended_bets'] == 2
    assert report['total_stake'] == 900.0 and report['expected_value'] == 190.0
