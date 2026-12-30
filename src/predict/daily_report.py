"""
Daily betting report generator with multiple output formats.
"""
import logging
from datetime import date, datetime
from typing import Dict, Optional

import pandas as pd
from pathlib import Path
from .predict_games import predict_daily_games

logger = logging.getLogger(__name__)

__all__ = ["ReportFormatter", "generate_daily_report", "DEFAULT_BANKROLL"]

# Default bankroll constant
DEFAULT_BANKROLL = 10000


class ReportFormatter:
    """Formats betting reports in various output formats."""

    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.reports_dir = self.project_root / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def format_currency(self, amount: float) -> str:
        """Format currency values."""
        return f"${amount:,.2f}"

    def format_percentage(self, value: float) -> str:
        """Format percentage values."""
        return f"{value * 100:.2f}%"


def generate_daily_report(target_date: date = None, bankroll: float = DEFAULT_BANKROLL,
                          predictions: Optional[pd.DataFrame] = None,
                          betting_recommendations: Optional[pd.DataFrame] = None) -> Dict:
    """Generate a daily betting report.

    Pass the day's ``predictions`` and ``betting_recommendations`` when they
    already exist (as the daily pipeline does): the report then describes exactly
    the bets that were logged, and odds are not fetched a second time. Without
    them, predictions and bets are computed here.
    """
    from stake.kelly_criterion import calculate_daily_bets
    
    if target_date is None:
        target_date = date.today()
    
    logger.info("Generating daily report for %s", target_date)
    
    if predictions is None:
        predictions = predict_daily_games(target_date)
    total_games = len(predictions)
    
    # Initialize default values
    recommended_bets = 0
    total_stake = 0.0
    expected_value = 0.0
    
    # Calculate betting recommendations if we have predictions
    if not predictions.empty:
        try:
            if betting_recommendations is None:
                betting_recommendations, _ = calculate_daily_bets(predictions, bankroll)
            recommended_bets = betting_recommendations['recommended_bet'].sum()
            total_stake = betting_recommendations['stake_amount'].sum()
            expected_value = betting_recommendations['expected_value'].sum()
        except Exception as exc:
            # If calculation fails, keep defaults and log the error
            logger.exception("Betting calculation failed")
    
    # Simple report structure
    report = {
        'date': target_date.strftime('%Y-%m-%d'),
        'bankroll': bankroll,
        'total_games': total_games,
        'recommended_bets': recommended_bets,
        'total_stake': total_stake,
        'expected_value': expected_value,
        'games': predictions.to_dict('records') if not predictions.empty else [],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'summary': f"Daily report generated for {target_date}"
    }
    
    logger.info("Report generated successfully")
    return report


if __name__ == "__main__":
    report = generate_daily_report()
    logger.info("Report: %s", report)
