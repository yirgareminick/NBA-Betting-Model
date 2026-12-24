"""
Unit Tests for Kelly Criterion Implementation

Tests for the betting strategy and bankroll management functions.
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from stake.kelly_criterion import KellyCriterion, calculate_daily_bets

# Odds captured just now, so the stale-odds guardrail treats them as current.
FRESH = pd.Timestamp.now(tz='UTC')


class TestKellyCriterion(unittest.TestCase):
    """Test cases for Kelly Criterion calculations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.kelly = KellyCriterion({
            'kelly_fraction': 0.5,
            'min_edge': 0.02,
            'max_bet_size': 0.1
        })
        self.bankroll = 10000
    
    def test_kelly_fraction_calculation(self):
        """Test basic Kelly fraction calculation."""
        # Test case: 60% win prob, 2.0 odds
        p_win = 0.6
        odds = 2.0
        kelly_frac = self.kelly.calculate_kelly_fraction(p_win, odds)
        
        # Expected: (2.0-1)*0.6 - 0.4 / (2.0-1) = 0.2
        expected = 0.2
        self.assertAlmostEqual(kelly_frac, expected, places=3)
    
    def test_fractional_kelly(self):
        """Test fractional Kelly calculation."""
        p_win = 0.6
        odds = 2.0
        stake = self.kelly.fractional_kelly(p_win, odds, self.bankroll)
        
        # Expected: 0.2 * 0.5 * 10000 = 1000
        expected = 1000
        self.assertAlmostEqual(stake, expected, places=0)
    
    def test_max_bet_constraint(self):
        """Test maximum bet size constraint."""
        # Very high edge case
        p_win = 0.9
        odds = 2.0
        stake = self.kelly.fractional_kelly(p_win, odds, self.bankroll)
        
        # Should be capped at 10% of bankroll = 1000
        max_allowed = self.bankroll * self.kelly.max_bet_size
        self.assertLessEqual(stake, max_allowed)
    
    def test_negative_edge_handling(self):
        """Test that negative edges return 0 stake."""
        p_win = 0.4  # Low probability
        odds = 1.5   # Low odds
        stake = self.kelly.fractional_kelly(p_win, odds, self.bankroll)
        
        self.assertEqual(stake, 0.0)
    
    def test_bet_size_calculation_with_dataframe(self):
        """Test bet size calculation with DataFrame input."""
        sample_data = {
            'best_bet_prob': [0.65, 0.55, 0.45],
            'best_bet_odds': [1.8, 2.2, 2.0],
            'best_bet_edge': [0.08, 0.01, -0.05],
            'odds_timestamp': [FRESH] * 3,
        }
        predictions_df = pd.DataFrame(sample_data)
        
        betting_results = self.kelly.calculate_bet_sizes(predictions_df, self.bankroll)
        
        # Should have 1 recommended bet (edge >= 0.02)
        recommended_bets = betting_results['recommended_bet'].sum()
        self.assertEqual(recommended_bets, 1)
        
        # Check that negative edge bet is not recommended
        negative_edge_row = betting_results[betting_results['best_bet_edge'] < 0]
        self.assertFalse(negative_edge_row['recommended_bet'].any())
    
    def test_simulation_outcomes(self):
        """Test betting outcome simulation."""
        sample_data = {
            'best_bet_prob': [0.65],
            'best_bet_odds': [1.8],
            'best_bet_edge': [0.08],
            'odds_timestamp': [FRESH],
        }
        predictions_df = pd.DataFrame(sample_data)
        
        betting_results = self.kelly.calculate_bet_sizes(predictions_df, self.bankroll)
        simulation = self.kelly.simulate_betting_outcomes(betting_results, num_simulations=100)
        
        # Check simulation results structure
        required_keys = ['mean_return', 'std_return', 'prob_profit', 'percentile_5', 'percentile_95']
        for key in required_keys:
            self.assertIn(key, simulation)
        
        # Probability of profit should be reasonable for positive edge
        self.assertGreater(simulation['prob_profit'], 0.4)
        self.assertLess(simulation['prob_profit'], 0.9)


class TestDailyBetsCalculation(unittest.TestCase):
    """Test cases for daily betting calculations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.sample_predictions = pd.DataFrame({
            'game_id': ['game1', 'game2', 'game3'],
            'home_team': ['LAL', 'GSW', 'BOS'],
            'away_team': ['BOS', 'PHX', 'MIA'],
            'best_bet_prob': [0.65, 0.55, 0.45],
            'best_bet_odds': [1.8, 2.2, 2.0],
            'best_bet_edge': [0.08, 0.01, -0.05],
            'best_bet_team': ['LAL', 'GSW', 'BOS'],
            'odds_timestamp': [FRESH] * 3,
        })
        self.bankroll = 10000
    
    def test_calculate_daily_bets(self):
        """Test complete daily betting calculation."""
        betting_recommendations, simulation_results = calculate_daily_bets(
            self.sample_predictions, self.bankroll
        )
        
        # Should return DataFrames/dicts
        self.assertIsInstance(betting_recommendations, pd.DataFrame)
        self.assertIsInstance(simulation_results, dict)
        
        # Should have same number of rows as input
        self.assertEqual(len(betting_recommendations), len(self.sample_predictions))
        
        # Should have recommended bet columns
        required_columns = ['recommended_bet', 'stake_amount', 'expected_value']
        for col in required_columns:
            self.assertIn(col, betting_recommendations.columns)
    
    def test_empty_predictions_handling(self):
        """Test handling of empty predictions DataFrame."""
        empty_df = pd.DataFrame()

        betting_recommendations, simulation_results = calculate_daily_bets(empty_df, self.bankroll)

        self.assertIsInstance(betting_recommendations, pd.DataFrame)
        self.assertTrue(betting_recommendations.empty)
        self.assertIsInstance(simulation_results, dict)
        self.assertEqual(simulation_results['mean_return'], 0.0)

    def test_empty_predictions_keeps_schema(self):
        """Empty predictions should preserve original schema and add bet columns."""
        empty_df = pd.DataFrame({
            'game_id': pd.Series(dtype=str),
            'best_bet_prob': pd.Series(dtype=float),
            'best_bet_odds': pd.Series(dtype=float),
            'best_bet_edge': pd.Series(dtype=float),
        })

        betting_recommendations, simulation_results = calculate_daily_bets(empty_df, self.bankroll)

        self.assertEqual(set(empty_df.columns).union({'recommended_bet', 'stake_amount', 'expected_value', 'kelly_fraction'}),
                         set(betting_recommendations.columns))
        self.assertTrue(betting_recommendations.empty)
        self.assertEqual(simulation_results['mean_return'], 0.0)


class TestBettingGuardrails(unittest.TestCase):
    """Daily stake cap and missing/stale odds handling."""

    NOW = pd.Timestamp('2026-01-10 18:00', tz='UTC')

    def setUp(self):
        self.config = {
            'kelly_fraction': 0.5,
            'min_edge': 0.02,
            'max_bet_size': 0.1,
            'max_daily_stake': 0.25,
            'max_odds_age_minutes': 30,
            # These tests use large edges to reach the daily cap; the edge limit
            # has its own tests (test_suspicious_edge_*).
            'max_edge': 1.0,
        }
        self.kelly = KellyCriterion(self.config)
        self.bankroll = 10000

    def test_suspicious_edge_is_never_bet(self):
        kelly = KellyCriterion({**self.config, 'max_edge': 0.10})
        result = kelly.calculate_bet_sizes(self._frame([0.55, 0.65], [2.0, 2.0]), self.bankroll, now=self.NOW)

        by_game = result.set_index('game_id')
        self.assertIsNone(by_game.loc['g0', 'exclusion_reason'])       # 5% edge: bet
        self.assertTrue(by_game.loc['g0', 'recommended_bet'])
        self.assertEqual(by_game.loc['g1', 'exclusion_reason'], 'suspicious_edge')  # 15% edge
        self.assertFalse(by_game.loc['g1', 'recommended_bet'])
        self.assertEqual(by_game.loc['g1', 'stake_amount'], 0.0)

    def test_suspicious_edge_limit_defaults_to_ten_percent(self):
        defaults = {k: v for k, v in self.config.items() if k != 'max_edge'}
        self.assertEqual(KellyCriterion(defaults).max_edge, 0.10)
        self.assertEqual(KellyCriterion().max_edge, 0.10)  # configs/model.yml

    def _frame(self, probs, odds, timestamps=None):
        odds = pd.Series(odds, dtype=object)
        numeric_odds = pd.to_numeric(odds, errors='coerce')
        frame = pd.DataFrame({
            'game_id': [f'g{i}' for i in range(len(probs))],
            'best_bet_prob': probs,
            'best_bet_odds': odds,
            'best_bet_edge': [p - 1 / o if o and o > 0 else np.nan for p, o in zip(probs, numeric_odds)],
        })
        if timestamps is not False:
            frame['odds_timestamp'] = timestamps if timestamps is not None else [self.NOW] * len(probs)
        return frame

    def test_daily_cap_limits_total_stake_and_keeps_order(self):
        probs = [0.60 + 0.02 * i for i in range(10)]
        frame = self._frame(probs, [2.0] * 10)

        uncapped = KellyCriterion({**self.config, 'max_daily_stake': 10.0}).calculate_bet_sizes(
            frame, self.bankroll, now=self.NOW)
        capped = self.kelly.calculate_bet_sizes(frame, self.bankroll, now=self.NOW)

        self.assertGreater(uncapped['stake_amount'].sum(), 0.25 * self.bankroll)
        self.assertLessEqual(capped['stake_amount'].sum(), 0.25 * self.bankroll + 1e-6)
        self.assertAlmostEqual(capped['stake_amount'].sum(), 0.25 * self.bankroll, places=6)
        self.assertTrue(capped['daily_cap_applied'].all())
        self.assertFalse(capped['stake_amount'].isna().any())

        by_game = lambda df: df.set_index('game_id').loc[frame['game_id']]
        ratio = by_game(capped)['stake_amount'] / by_game(uncapped)['stake_amount']
        self.assertTrue(np.allclose(ratio, ratio.iloc[0]))
        expected_ev = by_game(capped)['stake_amount'] * (np.array(probs) * (2.0 - 1) - (1 - np.array(probs)))
        self.assertTrue(np.allclose(by_game(capped)['expected_value'], expected_ev))

    def test_cap_not_applied_when_under_limit(self):
        result = self.kelly.calculate_bet_sizes(self._frame([0.6], [2.0]), self.bankroll, now=self.NOW)

        self.assertFalse(result['daily_cap_applied'].any())
        self.assertAlmostEqual(result['stake_amount'].sum(), 1000.0)

    def test_missing_or_invalid_odds_are_never_bet(self):
        frame = self._frame([0.6] * 5, [np.nan, None, 0, 1.0, 2.0])
        frame['best_bet_edge'] = 0.1  # even with an edge supplied, bad odds must be skipped

        result = self.kelly.calculate_bet_sizes(frame, self.bankroll, now=self.NOW).set_index('game_id')

        for game_id in ['g0', 'g1', 'g2', 'g3']:
            self.assertFalse(result.loc[game_id, 'recommended_bet'])
            self.assertEqual(result.loc[game_id, 'stake_amount'], 0.0)
            self.assertEqual(result.loc[game_id, 'exclusion_reason'], 'missing_odds')
        self.assertTrue(result.loc['g4', 'recommended_bet'])
        self.assertFalse(result['stake_amount'].isna().any())

    def test_stale_odds_are_excluded(self):
        timestamps = [self.NOW - pd.Timedelta(minutes=31), self.NOW - pd.Timedelta(minutes=5)]
        result = self.kelly.calculate_bet_sizes(
            self._frame([0.6, 0.6], [2.0, 2.0], timestamps), self.bankroll, now=self.NOW
        ).set_index('game_id')

        self.assertFalse(result.loc['g0', 'recommended_bet'])
        self.assertEqual(result.loc['g0', 'exclusion_reason'], 'stale_odds')
        self.assertTrue(result.loc['g1', 'recommended_bet'])
        self.assertIsNone(result.loc['g1', 'exclusion_reason'])

    def test_missing_timestamps_are_excluded(self):
        result = self.kelly.calculate_bet_sizes(
            self._frame([0.6, 0.6], [2.0, 2.0], [None, self.NOW]), self.bankroll, now=self.NOW
        ).set_index('game_id')

        self.assertEqual(result.loc['g0', 'exclusion_reason'], 'missing_odds_timestamp')
        self.assertTrue(result.loc['g1', 'recommended_bet'])

    def test_no_timestamp_column_means_no_bets(self):
        result = self.kelly.calculate_bet_sizes(
            self._frame([0.7, 0.65], [2.0, 2.0], timestamps=False), self.bankroll, now=self.NOW)

        self.assertFalse(result['recommended_bet'].any())
        self.assertEqual(result['stake_amount'].sum(), 0.0)
        self.assertTrue((result['exclusion_reason'] == 'missing_odds_timestamp').all())

    def test_invalid_bankroll_raises(self):
        frame = self._frame([0.6], [2.0])
        for bankroll in (-1, float('nan'), float('inf'), 'abc'):
            with self.assertRaises(ValueError):
                self.kelly.calculate_bet_sizes(frame, bankroll, now=self.NOW)

    def test_zero_bankroll_places_no_bets(self):
        result = self.kelly.calculate_bet_sizes(self._frame([0.6], [2.0]), 0, now=self.NOW)

        self.assertEqual(result['stake_amount'].sum(), 0.0)
        self.assertFalse(result['recommended_bet'].any())

    def test_kelly_fraction_rejects_non_finite_inputs(self):
        for p_win, odds in [(np.nan, 2.0), (0.6, np.nan), (0.6, np.inf), (None, 2.0), (0.6, None)]:
            self.assertEqual(self.kelly.calculate_kelly_fraction(p_win, odds), 0.0)


if __name__ == '__main__':
    # Run the tests
    unittest.main(verbosity=2)
