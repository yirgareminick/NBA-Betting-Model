"""
Betting probabilities blend the model with the market's margin-free probability.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from predict.predict_games import NBAPredictor, _betting_config  # noqa: E402
from tracking.bet_log import load_bet_log, record_recommendations  # noqa: E402


def _predictions():
    """Underdog 'value' bets like SAC 41.8% at 3.21 and LAC 47% at 2.51 (favourite prices assumed)."""
    return pd.DataFrame({
        'game_id': ['sac', 'lac'], 'game_date': [date(2026, 12, 23)] * 2,
        'home_team': ['SAC', 'LAC'], 'away_team': ['DAL', 'GSW'],
        'home_prob': [0.418, 0.47], 'away_prob': [0.582, 0.53],
        'home_odds': [3.21, 2.51], 'away_odds': [1.36, 1.56],
    })


def _edges(weight):
    return NBAPredictor.__new__(NBAPredictor).calculate_betting_edges(_predictions(), model_weight=weight)


def test_market_probability_removes_the_margin():
    result = _edges(0.25)
    total = result['home_market_prob'] + result['away_market_prob']
    assert total.round(9).eq(1).all()
    assert result.loc[0, 'home_market_prob'] < result.loc[0, 'home_implied_prob']


def test_blend_weights_model_and_market():
    result = _edges(0.25)
    expected = 0.25 * 0.418 + 0.75 * result.loc[0, 'home_market_prob']
    assert result.loc[0, 'home_bet_prob'] == pytest.approx(expected)
    assert result.loc[0, 'home_prob'] == 0.418  # the model's own probability is kept


def test_underdog_disagreements_shrink_below_the_minimum_edge():
    """A 10-point disagreement with a sharp market is mostly model error, not value."""
    raw = _edges(1.0)
    blended = _edges(0.25)
    assert (raw['best_bet_edge'] > 0.07).all()
    assert (blended['best_bet_edge'] < 0.02).all()


def test_full_model_weight_reproduces_the_old_edges():
    result = _edges(1.0)
    assert result.loc[0, 'home_edge'] == pytest.approx(0.418 - 1 / 3.21)
    assert result.loc[0, 'best_bet_prob'] == result.loc[0, 'best_bet_model_prob']


def test_zero_model_weight_never_finds_an_edge():
    assert (_edges(0.0)['best_bet_edge'] < 0).all()


def test_missing_odds_leave_no_edge():
    predictions = _predictions().head(1).assign(home_odds=None)
    result = NBAPredictor.__new__(NBAPredictor).calculate_betting_edges(predictions, model_weight=0.25)
    assert pd.isna(result.loc[0, 'home_edge']) and pd.isna(result.loc[0, 'home_market_prob'])


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_invalid_weight_is_rejected(weight):
    with pytest.raises(ValueError):
        _edges(weight)


def test_weight_comes_from_config():
    assert _betting_config()['model_weight'] == 0.25


def test_bet_log_keeps_the_models_own_probability(tmp_path):
    bets = _edges(0.25).assign(recommended_bet=True, stake_amount=10.0)
    record_recommendations(bets, {'model_sha256': 'abc', 'created_at': 'now'}, db_path=tmp_path / 'p.db')

    log = load_bet_log(tmp_path / 'p.db').set_index('game_id')
    assert log.loc['sac', 'model_prob'] == pytest.approx(bets.loc[0, 'best_bet_model_prob'])
    assert log.loc['sac', 'model_prob'] != pytest.approx(bets.loc[0, 'best_bet_prob'])
