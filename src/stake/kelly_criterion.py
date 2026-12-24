"""
Kelly Criterion Implementation for NBA Betting

This module provides betting strategy functions using the Kelly criterion
to determine optimal bet sizes based on edge and bankroll management.
"""

import math
from datetime import datetime, timezone

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import yaml
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class KellyCriterion:
    """Kelly criterion calculator for NBA betting."""

    def __init__(self, config: Dict = None):
        self.config = config or self._load_default_config()
        self.min_edge = self.config.get('min_edge', 0.02)
        self.max_bet_size = self.config.get('max_bet_size', 0.1)
        self.kelly_fraction = self.config.get('kelly_fraction', 0.5)
        # Total stake across one day's bets, as a fraction of bankroll.
        self.max_daily_stake = self.config.get('max_daily_stake', 0.25)
        # Odds older than this (or without a timestamp) are never sized.
        self.max_odds_age_minutes = self.config.get('max_odds_age_minutes', 30)
        # Team stats must come from completed games no older than this.
        self.max_stats_age_days = self.config.get('max_stats_age_days', 7)
        # An edge above this is treated as a model or data error, not value.
        self.max_edge = self.config.get('max_edge', 0.10)

    def _load_default_config(self) -> Dict:
        """Load default betting configuration."""
        project_root = Path(__file__).parent.parent.parent
        config_file = project_root / "configs" / "model.yml"

        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                return config.get('betting', {})
        except FileNotFoundError:
            return {
                'kelly_fraction': 0.5,
                'min_edge': 0.02,
                'max_bet_size': 0.1,
                'max_daily_stake': 0.25,
                'max_odds_age_minutes': 30,
                'max_stats_age_days': 7,
                'max_edge': 0.10,
            }

    def calculate_kelly_fraction(self, p_win: float, odds: float) -> float:
        """Calculate the Kelly fraction for a single bet."""
        try:
            p_win = float(p_win)
            odds = float(odds)
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(p_win) and math.isfinite(odds)):
            return 0.0
        if p_win <= 0 or p_win >= 1 or odds <= 1:
            return 0.0

        b = odds - 1  # Net odds (profit per unit bet)
        q = 1 - p_win  # Probability of losing

        # Kelly formula: f = (bp - q) / b
        kelly_fraction = (b * p_win - q) / b

        return max(0, kelly_fraction)

    def fractional_kelly(self, p_win: float, odds: float, bankroll: float,
                        kelly_fraction: Optional[float] = None) -> float:
        """Calculate stake size using fractional Kelly."""
        if kelly_fraction is None:
            kelly_fraction = self.kelly_fraction

        full_kelly = self.calculate_kelly_fraction(p_win, odds)
        fractional_kelly = full_kelly * kelly_fraction

        # Apply maximum bet size constraint
        max_stake = bankroll * self.max_bet_size
        optimal_stake = bankroll * fractional_kelly

        return min(optimal_stake, max_stake)

    @staticmethod
    def _validate_bankroll(bankroll) -> float:
        try:
            bankroll = float(bankroll)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bankroll must be a number, got {bankroll!r}") from exc
        if not math.isfinite(bankroll) or bankroll < 0:
            raise ValueError(f"bankroll must be a finite, non-negative number, got {bankroll!r}")
        return bankroll

    @staticmethod
    def _utc_now(now=None) -> pd.Timestamp:
        timestamp = pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
        return timestamp.tz_localize('UTC') if timestamp.tzinfo is None else timestamp.tz_convert('UTC')

    def _exclusion_reasons(self, betting_df: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
        """Return why each row cannot be bet on, or None when it is eligible."""
        p_win = pd.to_numeric(betting_df['best_bet_prob'], errors='coerce').astype(float)
        odds = pd.to_numeric(betting_df['best_bet_odds'], errors='coerce').astype(float)
        edge = pd.to_numeric(betting_df['best_bet_edge'], errors='coerce').astype(float)

        if 'odds_timestamp' in betting_df.columns:
            odds_time = pd.to_datetime(betting_df['odds_timestamp'], utc=True, errors='coerce')
            age_minutes = (now - odds_time).dt.total_seconds() / 60
        else:
            odds_time = pd.Series(pd.NaT, index=betting_df.index)
            age_minutes = pd.Series(np.nan, index=betting_df.index)

        # The first matching rule names the reason.
        rules = [
            ('fallback_model', betting_df['model_is_fallback'].fillna(False).astype(bool)
             if 'model_is_fallback' in betting_df.columns else False),
            ('missing_odds', ~(np.isfinite(odds) & (odds > 1))),
            ('invalid_probability', ~(np.isfinite(p_win) & (p_win > 0) & (p_win < 1))),
            ('missing_edge', ~np.isfinite(edge)),
            ('below_min_edge', edge < self.min_edge),
            ('suspicious_edge', edge > self.max_edge),
            ('missing_odds_timestamp', odds_time.isna()),
            ('future_odds_timestamp', age_minutes < -5),
            ('stale_odds', age_minutes > self.max_odds_age_minutes),
        ]
        # Once a game starts the odds are live in-game prices; the pre-game model
        # must not be compared against them. Unknown start time: not bet either.
        if 'commence_time' in betting_df.columns:
            start = pd.to_datetime(betting_df['commence_time'], utc=True, errors='coerce')
            rules.insert(2, ('missing_start_time', start.isna()))
            rules.insert(2, ('game_started', start <= now))
        # Predictions say where their team stats came from; only real game history
        # that is recent enough may be bet on.
        if 'features_source' in betting_df.columns:
            rules.append(('placeholder_team_stats', betting_df['features_source'] != 'game_history'))
        if 'stats_age_days' in betting_df.columns:
            stats_age = pd.to_numeric(betting_df['stats_age_days'], errors='coerce')
            rules.append(('stale_team_stats', stats_age > self.max_stats_age_days))
        reasons = pd.Series([None] * len(betting_df), index=betting_df.index, dtype=object)
        for reason, mask in rules:
            mask = pd.Series(mask, index=betting_df.index).fillna(False).astype(bool)
            reasons[mask & reasons.isna()] = reason
        return reasons

    def calculate_bet_sizes(self, predictions_df: pd.DataFrame, bankroll: float,
                            now: Optional[datetime] = None) -> pd.DataFrame:
        """Calculate bet sizes for multiple games.

        Only rows with valid odds, probability and edge, and odds timestamped within
        ``max_odds_age_minutes`` of ``now``, are sized. The day's total stake is capped
        at ``max_daily_stake`` x bankroll by scaling every stake down proportionally.
        """
        bankroll = self._validate_bankroll(bankroll)
        logger.info(f"Calculating bet sizes for bankroll: ${bankroll:,.2f}")

        betting_df = predictions_df.copy()

        betting_df['recommended_bet'] = False
        betting_df['stake_amount'] = 0.0
        betting_df['expected_value'] = 0.0
        betting_df['kelly_fraction'] = 0.0
        betting_df['exclusion_reason'] = self._exclusion_reasons(betting_df, self._utc_now(now))
        betting_df['daily_cap_applied'] = False

        excluded = betting_df['exclusion_reason'].dropna()
        if 'odds_timestamp' not in betting_df.columns and len(betting_df):
            logger.warning("No odds_timestamp column: odds are unverified, so no bets are sized")
        for reason, count in excluded.value_counts().items():
            logger.info("Excluded %s game(s): %s", count, reason)

        eligible = betting_df['exclusion_reason'].isna()
        if not eligible.any() or bankroll == 0:
            logger.warning("No bets meet the eligibility requirements")
            return betting_df

        # Calculate stakes for eligible bets
        for idx in betting_df.index[eligible]:
            row = betting_df.loc[idx]
            p_win = float(row['best_bet_prob'])
            odds = float(row['best_bet_odds'])

            kelly_frac = self.calculate_kelly_fraction(p_win, odds)
            stake = self.fractional_kelly(p_win, odds, bankroll)
            if stake <= 0:
                betting_df.loc[idx, 'exclusion_reason'] = 'no_positive_stake'
                continue

            betting_df.loc[idx, 'recommended_bet'] = True
            betting_df.loc[idx, 'stake_amount'] = stake
            betting_df.loc[idx, 'kelly_fraction'] = kelly_frac

        # Cap the day's total stake, keeping the relative sizes of the bets.
        total_stake = betting_df['stake_amount'].sum()
        daily_limit = bankroll * self.max_daily_stake
        if total_stake > daily_limit > 0:
            scale = daily_limit / total_stake
            betting_df['stake_amount'] = betting_df['stake_amount'] * scale
            betting_df['daily_cap_applied'] = True
            logger.warning(
                f"Daily stake cap applied: ${total_stake:,.2f} scaled to ${daily_limit:,.2f} "
                f"({self.max_daily_stake:.0%} of bankroll)"
            )

        recommended = betting_df['recommended_bet']
        p_rec = betting_df.loc[recommended, 'best_bet_prob'].astype(float)
        odds_rec = betting_df.loc[recommended, 'best_bet_odds'].astype(float)
        betting_df.loc[recommended, 'expected_value'] = (
            betting_df.loc[recommended, 'stake_amount'] * (p_rec * (odds_rec - 1) - (1 - p_rec))
        )

        # Sort by expected value (highest first)
        betting_df = betting_df.sort_values('expected_value', ascending=False)

        total_stake = betting_df['stake_amount'].sum()
        total_ev = betting_df['expected_value'].sum()
        num_bets = betting_df['recommended_bet'].sum()

        logger.info(f"Recommended {num_bets} bets, ${total_stake:,.2f} total stake, ${total_ev:,.2f} EV")

        return betting_df

    def simulate_betting_outcomes(self, betting_df: pd.DataFrame,
                                 num_simulations: int = 1000) -> Dict:
        """Simulate betting outcomes to assess risk with optimized performance."""
        recommended_bets = betting_df[betting_df['recommended_bet']].copy()

        if recommended_bets.empty:
            return {'mean_return': 0, 'std_return': 0, 'prob_profit': 0}

        # Extract bet data for vectorized operations
        stakes = recommended_bets['stake_amount'].values
        p_wins = recommended_bets['best_bet_prob'].values
        odds = recommended_bets['best_bet_odds'].values
        
        # Pre-calculate profit/loss amounts
        win_returns = stakes * (odds - 1)  # Profit on win
        loss_returns = -stakes              # Loss on loss
        
        # Vectorized simulation using numpy with deterministic pseudo-random values
        rng = np.random.default_rng(42)
        random_outcomes = rng.random((num_simulations, len(stakes)))
        wins = random_outcomes < p_wins[np.newaxis, :]
        
        # Calculate returns for each simulation
        returns = np.where(wins, win_returns, loss_returns)
        simulations = returns.sum(axis=1)

        simulations = np.array(simulations)

        return {
            'mean_return': float(simulations.mean()),
            'std_return': float(simulations.std()),
            'prob_profit': float((simulations > 0).mean()),
            'percentile_5': float(np.percentile(simulations, 5)),
            'percentile_95': float(np.percentile(simulations, 95)),
            'max_loss': float(simulations.min()),
            'max_gain': float(simulations.max())
        }


def calculate_daily_bets(predictions_df: pd.DataFrame, bankroll: float,
                        config: Dict = None, now: Optional[datetime] = None) -> Tuple[pd.DataFrame, Dict]:
    """Main function to calculate daily betting recommendations."""
    logger.info("Starting daily betting analysis")

    if predictions_df is None:
        predictions_df = pd.DataFrame()

    if predictions_df.empty:
        empty_bets = predictions_df.copy()
        for column, dtype in {
            'recommended_bet': bool,
            'stake_amount': float,
            'expected_value': float,
            'kelly_fraction': float,
        }.items():
            empty_bets[column] = pd.Series(dtype=dtype)
        return empty_bets, {
            'mean_return': 0.0,
            'std_return': 0.0,
            'prob_profit': 0.0,
            'percentile_5': 0.0,
            'percentile_95': 0.0,
            'max_loss': 0.0,
            'max_gain': 0.0,
        }

    kelly = KellyCriterion(config)

    # Calculate bet sizes
    betting_recommendations = kelly.calculate_bet_sizes(predictions_df, bankroll, now=now)

    # Simulate outcomes
    simulation_results = kelly.simulate_betting_outcomes(betting_recommendations)

    logger.info(f"Simulation: Expected ${simulation_results['mean_return']:,.2f}, "
               f"Profit prob: {simulation_results['prob_profit']:.1%}")

    return betting_recommendations, simulation_results


# Legacy function for backward compatibility
def fractional_kelly(p_win: float, odds: float, bankroll: float, k: float = 0.5) -> float:
    """Return stake size using fractional Kelly."""
    kelly = KellyCriterion({'kelly_fraction': k})
    return kelly.fractional_kelly(p_win, odds, bankroll)
