#!/usr/bin/env python3
"""
Enhanced Daily NBA Predictions and Betting Script

This script runs the complete daily NBA betting pipeline including:
- Data ingestion and updates
- Model performance monitoring
- Advanced predictions with multiple models
- Betting recommendations with risk management
- Performance tracking and reporting
- Automated notifications

Usage:
    python scripts/daily_betting_pipeline.py
    python scripts/daily_betting_pipeline.py --bankroll 15000 --retrain
    python scripts/daily_betting_pipeline.py --dry-run --notify
"""

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / "src"))

from scripts.logging_config import setup_basic_logging
from scripts.automation_base import AutomationBase
from predict.daily_report import generate_daily_report
from predict.predict_games import predict_daily_games
from stake.kelly_criterion import calculate_daily_bets
from tracking.bet_log import record_recommendations

setup_basic_logging()
logger = logging.getLogger(__name__)


class DailyBettingPipeline(AutomationBase):
    """Enhanced daily betting pipeline with full automation."""
    
    def __init__(self, config: dict = None):
        super().__init__("daily_betting_pipeline")
        self.config = config or self._load_config()
        self.project_root = Path(__file__).parent.parent
        
    def _load_config(self) -> dict:
        """Load configuration from file."""
        config_file = Path(__file__).parent.parent / "configs" / "model.yml"
        
        if config_file.exists():
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        else:
            return {
                'betting': {'kelly_fraction': 0.5, 'min_edge': 0.02, 'max_bet_size': 0.1},
                'thresholds': {'min_accuracy': 0.55, 'retrain_threshold': 0.05}
            }
    
    def log_message(self, message: str, level: str = "INFO"):
        """Proxy to the shared AutomationBase logger."""
        self.logger.log(getattr(logging, level, logging.INFO), message)

    def check_model_performance(self) -> dict:
        """Check current model performance and determine if retraining is needed."""
        try:
            model_file = self.project_root / "models" / "nba_model_latest.joblib"
            
            if not model_file.exists():
                self.log_message("No model found", "WARNING")
                return {'needs_retraining': True, 'reason': 'no_model'}
            
            return {'needs_retraining': False, 'reason': 'model_exists'}
            
        except Exception as e:
            self.log_message(f"Model check failed: {e}", "ERROR")
            return {'needs_retraining': False, 'error': str(e)}
    
    def retrain_model_if_needed(self, force_retrain: bool = False) -> bool:
        """Retrain model if performance has degraded."""
        performance_check = self.check_model_performance()
        
        if force_retrain or performance_check.get('needs_retraining', False):
            try:
                from models.train_model import train_model
                metrics = train_model()
                # Log a sensible metric if available
                acc = metrics.get('test_accuracy') if isinstance(metrics, dict) else None
                self.log_message(f"Model retrained: test_accuracy={acc}" if acc is not None else "Model retrained")
                return True
            except Exception as e:
                self.log_message(f"Retrain failed: {e}", "ERROR")
                return False
        return False
    
    def generate_predictions(self, target_date: date) -> dict:
        """Generate daily predictions."""
        try:
            predictions = predict_daily_games(target_date)
            
            if len(predictions) == 0:
                self.log_message("No games found")
                return {'predictions': predictions, 'games_found': 0}
            
            self.log_message(f"Predictions: {len(predictions)} games")
            return {'predictions': predictions, 'games_found': len(predictions)}
            
        except Exception as e:
            self.log_message(f"Prediction failed: {e}", "ERROR")
            return {'predictions': None, 'games_found': 0, 'error': str(e)}
    
    def calculate_betting_strategy(self, predictions, bankroll: float) -> dict:
        """Calculate betting recommendations."""
        try:
            betting_recommendations, simulation_results = calculate_daily_bets(
                predictions, bankroll, self.config.get('betting', {})
            )
            
            recommended_bets = betting_recommendations['recommended_bet'].sum()
            total_stake = betting_recommendations['stake_amount'].sum()
            expected_value = betting_recommendations['expected_value'].sum()
            
            self.log_message(f"Bets: {recommended_bets}, Stake: ${total_stake:.2f}, EV: ${expected_value:.2f}")
            
            return {
                'betting_recommendations': betting_recommendations,
                'simulation_results': simulation_results,
                'recommended_bets': recommended_bets,
                'total_stake': total_stake,
                'expected_value': expected_value
            }
            
        except Exception as e:
            self.log_message(f"Betting failed: {e}", "ERROR")
            return {'betting_recommendations': None, 'error': str(e)}
    
    def _load_model_metadata(self) -> dict:
        """Metadata of the model used for today's predictions (identifies the model version)."""
        metadata_file = self.project_root / "models" / "nba_model_latest_metadata.yml"
        if not metadata_file.exists():
            return {}
        with open(metadata_file, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def record_bets(self, betting_recommendations) -> dict:
        """Persist recommended bets so they can be settled and evaluated later."""
        try:
            logged = record_recommendations(betting_recommendations, self._load_model_metadata())
            self.log_message(f"Bet log: {logged} new bet(s) recorded")
            return {'bets_logged': logged}
        except Exception as e:
            self.log_message(f"Bet logging failed: {e}", "ERROR")
            return {'bets_logged': 0, 'bet_logging_error': str(e)}

    def generate_comprehensive_report(self, target_date: date, bankroll: float) -> dict:
        """Generate comprehensive daily report."""
        try:
            report = generate_daily_report(target_date, bankroll)
            self.log_message("Report generated")
            return report
        except Exception as e:
            self.log_message(f"Report failed: {e}", "ERROR")
            return {'error': str(e)}
    
    def track_performance(self, predictions, betting_data) -> dict:
        """Track daily performance."""
        try:
            return {
                'predictions_made': len(predictions),
                'bets_recommended': betting_data['recommended_bet'].sum() if not betting_data.empty else 0
            }
        except Exception as e:
            self.log_message(f"Tracking failed: {e}", "ERROR")
            return {'error': str(e)}
    
    def send_notifications(self, report_data: dict, notify_config: dict = None):
        """Log notification summary (placeholder for future notification system).

        `notify_config` is reserved for future notification integrations.
        """
        recommended_bets = report_data.get('recommended_bets', 0)
        expected_value = report_data.get('expected_value', 0)
        self.log_message(f"Daily summary: {recommended_bets} bets, ${expected_value:.2f} EV")
    
    def run_daily_pipeline(self, target_date: date = None, bankroll: float = 10000, 
                          retrain: bool = False, dry_run: bool = False, 
                          notify: bool = False) -> dict:
        """Run the complete daily betting pipeline."""
        if target_date is None:
            target_date = date.today()
        
        self.log_message(f"🏀 Pipeline: {target_date}, ${bankroll:,.2f}{' (DRY RUN)' if dry_run else ''}")
        
        pipeline_results = {
            'date': target_date.isoformat(),
            'bankroll': bankroll,
            'dry_run': dry_run,
            'started_at': datetime.now().isoformat()
        }
        
        try:
            # Step 1: Check model performance and retrain if needed
            if retrain or not dry_run:
                retrained = self.retrain_model_if_needed(retrain)
                pipeline_results['model_retrained'] = retrained
            
            # Step 2: Generate predictions
            prediction_results = self.generate_predictions(target_date)
            pipeline_results.update(prediction_results)
            
            if prediction_results['games_found'] == 0:
                self.log_message("No games today")
                pipeline_results['status'] = 'completed_no_games'
                return pipeline_results
            
            # Step 3: Calculate betting strategy
            betting_results = self.calculate_betting_strategy(
                prediction_results['predictions'], bankroll
            )
            pipeline_results.update(betting_results)

            # Step 3b: Record recommendations for later settlement and ROI/CLV tracking
            if not dry_run and betting_results.get('betting_recommendations') is not None:
                pipeline_results.update(self.record_bets(betting_results['betting_recommendations']))
            
            # Step 4: Generate comprehensive report
            if not dry_run:
                report = self.generate_comprehensive_report(target_date, bankroll)
                pipeline_results['report'] = report
                
                # Step 5: Track performance
                if 'betting_recommendations' in betting_results:
                    performance = self.track_performance(
                        prediction_results['predictions'],
                        betting_results['betting_recommendations']
                    )
                    pipeline_results['performance_tracking'] = performance
                
                # Step 6: Send notifications
                if notify:
                    notify_config = self.config.get('notifications', {})
                    self.send_notifications(report, notify_config)
            
            pipeline_results['status'] = 'completed_successfully'
            pipeline_results['completed_at'] = datetime.now().isoformat()
            
            self.log_message(f"✅ Done: {pipeline_results.get('recommended_bets', 0)} bets, ${pipeline_results.get('expected_value', 0):.2f} EV")
            
        except Exception as e:
            self.log_message(f"Pipeline failed: {e}", "ERROR")
            pipeline_results['status'] = 'failed'
            pipeline_results['error'] = str(e)
            
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}", "ERROR")
        
        return pipeline_results


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Enhanced daily NBA betting pipeline")
    
    parser.add_argument("--date", type=str, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--bankroll", type=float, default=10000, help="Betting bankroll")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--dry-run", action="store_true", help="Run without saving/betting")
    parser.add_argument("--notify", action="store_true", help="Send notifications")
    parser.add_argument("--config", type=str, help="Custom config file path")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed output")
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_arguments()
    
    # Parse target date
    if args.date:
        try:
            target_date = datetime.strptime(args.date, '%Y-%m-%d').date()
        except ValueError:
            logger.error("❌ Invalid date format. Use YYYY-MM-DD")
            sys.exit(1)
    else:
        target_date = date.today()
    
    # Load custom config if provided
    config = None
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            logger.error(f"❌ Config file not found: {config_path}")
            sys.exit(1)
    
    try:
        # Initialize and run pipeline
        pipeline = DailyBettingPipeline(config)
        
        results = pipeline.run_daily_pipeline(
            target_date=target_date,
            bankroll=args.bankroll,
            retrain=args.retrain,
            dry_run=args.dry_run,
            notify=args.notify
        )
        
        # Print summary if not quiet
        if not args.quiet:
            logger.info("📊 PIPELINE SUMMARY")
            logger.info("=" * 50)
            logger.info(f"Status: {results['status']}")
            logger.info(f"Games analyzed: {results.get('games_found', 0)}")
            logger.info(f"Recommended bets: {results.get('recommended_bets', 0)}")
            logger.info(f"Expected value: ${results.get('expected_value', 0):.2f}")
            
            if results.get('model_retrained'):
                logger.info("🔄 Model was retrained")
        
        # Exit with appropriate code
        sys.exit(0 if results['status'] in ['completed_successfully', 'completed_no_games'] else 1)
        
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


__all__ = ["DailyBettingPipeline", "parse_arguments", "main"]
