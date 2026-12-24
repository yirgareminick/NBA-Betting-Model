"""
NBA Game Prediction Module

This module handles loading trained models and making predictions for upcoming NBA games.
It processes current team statistics, odds data, and generates probability estimates.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date
from typing import Dict, Optional
import joblib
import yaml
import warnings
import sys
import logging
import hashlib
from sklearn.dummy import DummyClassifier
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root / "src"))

try:
    from features.build_features import FeatureEngineer
except ImportError:
    # Fallback if FeatureEngineer is not available
    FeatureEngineer = None

try:
    from ingest.live_data_fetcher import LiveNBADataFetcher
except ImportError:
    # Fallback if live data fetcher is not available
    LiveNBADataFetcher = None

try:
    from ingest.realtime_odds_integration import _team_code
except ImportError:
    def _team_code(team) -> str:
        return str(team).strip().upper()

# Share of the betting probability that comes from the model; the rest is the
# market's (margin-free) probability. Overridden by betting.model_weight.
DEFAULT_MODEL_WEIGHT = 0.25


def _betting_config() -> Dict:
    """The ``betting`` section of configs/model.yml (empty if unavailable)."""
    try:
        with open(project_root / "configs" / "model.yml", 'r', encoding='utf-8') as f:
            return (yaml.safe_load(f) or {}).get('betting') or {}
    except (OSError, yaml.YAMLError):
        return {}


# Feature source label for features computed from completed games (the only
# source the betting guardrails accept).
GAME_HISTORY_SOURCE = 'game_history'


def load_default_game_history():
    """Return ``(FeatureEngineer, completed games)`` from data/processed, or None if unavailable."""
    if FeatureEngineer is None:
        return None
    try:
        engineer = FeatureEngineer()
        return engineer, engineer.load_game_history()
    except FileNotFoundError as exc:
        logger.warning("No game history for live team features (%s); using placeholder stats", exc)
    except Exception:
        logger.exception("Could not load game history for live team features")
    return None


class NBAPredictor:
    """NBA game outcome predictor using trained models.
    
    This class loads trained NBA models and generates predictions for upcoming games,
    handling feature preparation and model inference for moneyline betting decisions.
    """

    def __init__(self, model_path: Optional[Path] = None):
        """Initialize the NBA predictor with model loading.
        
        Args:
            model_path: Optional path to trained model file. If None, uses latest model.
        """
        self.project_root = Path(__file__).parent.parent.parent
        self.model_path = model_path or self.project_root / "models" / "nba_model_latest.joblib"
        self.metadata_path = self.model_path.with_name(f"{self.model_path.stem}_metadata.yml")

        # Add simple cache for model and features
        self._model_cache = {}
        self._feature_cache = {}

        self.model = None
        self.feature_columns = None
        self.metadata = None
        # True when the saved artifact could not be used and a DummyClassifier stands in.
        self.is_fallback = False

        self._load_model()

    def _build_fallback_model(self, feature_count: int = 0):
        """Create a minimal sklearn classifier when the saved artifact is stale or placeholder data."""
        self.is_fallback = True
        feature_count = max(1, int(feature_count) if feature_count else 12)
        X = np.array([
            [0.0] * feature_count,
            [1.0] * feature_count,
        ], dtype=float)
        y = np.array([0, 1], dtype=int)
        fallback_model = DummyClassifier(strategy='prior')
        fallback_model.fit(X, y)
        return fallback_model

    def _coerce_model(self, loaded_model, feature_count: int = 0):
        """Accept valid estimator objects and gracefully fall back for placeholder artifacts."""
        if hasattr(loaded_model, 'predict_proba') and hasattr(loaded_model, 'predict'):
            return loaded_model

        if isinstance(loaded_model, dict):
            for key in ('model', 'estimator', 'classifier', 'pipeline', 'model_obj'):
                candidate = loaded_model.get(key)
                if candidate is not None and hasattr(candidate, 'predict_proba') and hasattr(candidate, 'predict'):
                    return candidate

            nested_model = next(
                (value for value in loaded_model.values() if hasattr(value, 'predict_proba') and hasattr(value, 'predict')),
                None,
            )
            if nested_model is not None:
                return nested_model

        logger.error(
            "Model artifact at %s was not a valid estimator; using fallback classifier.",
            self.model_path,
        )
        return self._build_fallback_model(feature_count)

    def _load_model(self):
        """Load the trained model and its metadata from disk."""
        # Check cache first
        cache_key = str(self.model_path)
        if cache_key in self._model_cache:
            cached_data = self._model_cache[cache_key]
            self.model = cached_data['model']
            self.feature_columns = cached_data['feature_columns']
            self.metadata = cached_data['metadata']
            return

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = yaml.safe_load(f) or {}

        if not isinstance(self.metadata.get('feature_columns'), list):
            raise ValueError(f"Invalid metadata: 'feature_columns' missing or not a list in {self.metadata_path}")

        self.feature_columns = self.metadata['feature_columns']

        loaded_model = joblib.load(self.model_path)
        self.model = self._coerce_model(loaded_model, len(self.feature_columns))

        expected_sha = self.metadata.get('model_sha256')
        if expected_sha:
            digest = hashlib.sha256()
            with open(self.model_path, 'rb') as model_file:
                for chunk in iter(lambda: model_file.read(8192), b''):
                    digest.update(chunk)

            if digest.hexdigest() != expected_sha:
                logger.error("Model integrity check failed: %s. Falling back to a default classifier.", self.model_path)
                self.model = self._build_fallback_model(len(self.feature_columns))
        else:
            logger.warning("Model metadata has no model_sha256: %s", self.metadata_path)

    def get_upcoming_games(self, target_date: date = None) -> pd.DataFrame:
        """Get upcoming games for prediction using real-time data."""
        if target_date is None:
            target_date = date.today()



        # Try to use live data fetcher
        if LiveNBADataFetcher is not None:
            try:
                fetcher = LiveNBADataFetcher()
                games = fetcher.get_todays_games(target_date)

                if isinstance(games, pd.DataFrame) and not games.empty:
                    # Add current betting odds
                    games = fetcher.add_current_odds(games)
                    return games

            except Exception as exc:
                logger.exception("Live data lookup failed")

        # Fallback to sample data for development/testing
        games = pd.DataFrame({
            'game_id': ['sample_game_1', 'sample_game_2'],
            'game_date': [target_date, target_date],
            'home_team': ['LAL', 'GSW'],
            'away_team': ['BOS', 'PHX'],
            'home_odds': [1.85, 2.10],
            'away_odds': [1.95, 1.75],
            'game_time': ['20:00:00', '22:30:00'],
            'game_status': ['Scheduled', 'Scheduled'],
            'arena': ['Crypto.com Arena', 'Chase Center']
        })

        return games

    def prepare_prediction_features(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for prediction from games data using the trained model schema."""
        metadata = getattr(self, 'metadata', None) or {}
        feature_columns = getattr(self, 'feature_columns', None) or metadata.get('feature_columns')
        if not isinstance(feature_columns, list) or not feature_columns:
            feature_columns = [
                'is_home', 'avg_pts_last_10', 'avg_pts_allowed_last_10',
                'avg_point_diff_last_10', 'win_pct_last_10', 'win_pct_last_5',
                'avg_point_diff_last_5', 'rest_days', 'game_number_in_season',
                'season_win_pct', 'season_avg_pts', 'season_avg_pts_allowed'
            ]

        feature_rows = []
        feature_meta = []
        history = self._game_history()

        for _, game in games_df.iterrows():
            if 'game_date' in game and game['game_date'] is not None:
                game_date = game['game_date']
                if isinstance(game_date, str):
                    game_date = pd.to_datetime(game_date).date()
                elif hasattr(game_date, 'date'):
                    game_date = game_date.date()
            else:
                game_date = date.today()

            home_team = game.get('home_team', game.get('team_name'))
            away_team = game.get('away_team', game.get('opponent'))

            if pd.isna(home_team) or pd.isna(away_team):
                continue

            matchup = None
            if history is not None:
                engineer, games_history = history
                matchup = engineer.matchup_features(
                    games_history, _team_code(home_team), _team_code(away_team), game_date
                )

            if matchup is not None:
                # Same feature code as training, using only games before game_date.
                # Missing values stay NaN so the model's imputer handles them as in training.
                home_features, away_features = matchup['home'], matchup['away']
                stats_as_of = min(matchup['home_as_of'], matchup['away_as_of'])
                meta = {
                    'features_source': GAME_HISTORY_SOURCE,
                    'stats_as_of': stats_as_of,
                    'stats_age_days': (game_date - stats_as_of).days,
                }
                missing_as_nan = True
            else:
                home_features = self._build_team_features(str(home_team), str(away_team), True, game_date)
                away_features = self._build_team_features(str(away_team), str(home_team), False, game_date)
                meta = {
                    'features_source': 'missing_team_history' if history is not None else 'placeholder',
                    'stats_as_of': None,
                    'stats_age_days': None,
                }
                missing_as_nan = False

            feature_rows.append(self._normalize_feature_row(home_features, feature_columns, missing_as_nan))
            feature_rows.append(self._normalize_feature_row(away_features, feature_columns, missing_as_nan))
            feature_meta.append(meta)

        self._feature_meta = feature_meta

        if not feature_rows:
            return pd.DataFrame(columns=feature_columns)

        features_df = pd.DataFrame(feature_rows)
        features_df = features_df.reindex(columns=feature_columns, fill_value=0)
        return features_df

    def _game_history(self):
        """Completed-games history for live features, loaded once per predictor."""
        if not hasattr(self, '_history_cache'):
            self._history_cache = load_default_game_history()
        return self._history_cache

    def _normalize_feature_row(self, feature_row: Dict, feature_columns: list,
                               missing_as_nan: bool = False) -> Dict:
        """Align a team feature dict to the exact model schema without duplicating fields."""
        normalized = {}
        for column in feature_columns:
            value = feature_row.get(column)
            if value is None:
                value = np.nan if missing_as_nan and column != 'is_home' else 0
            if column == 'is_home':
                normalized[column] = int(bool(value))
            else:
                normalized[column] = float(value)
        return normalized

    def _build_team_features(self, team: str, opponent: str, is_home: bool, game_date: date) -> Dict:
        """Build features for a single team in a specific matchup."""
        # Try to get real team statistics first
        try:
            team_stats = self._get_real_team_stats(team, game_date)
            if team_stats:
                # Ensure win percentages are within [0, 1]
                for key in ['win_pct_last_10', 'win_pct_last_5', 'season_win_pct']:
                    if key in team_stats:
                        team_stats[key] = max(0.0, min(1.0, team_stats[key]))
                
                team_stats['is_home'] = int(is_home)
                return team_stats

        except Exception:
            logger.exception(f"Failed to get real stats for {team}")

        # Fallback to historical averages
        return self._get_historical_averages(team, opponent, is_home)

    def _get_real_team_stats(self, team: str, game_date: date) -> Optional[Dict]:
        """Get real team statistics from live data fetcher."""
        if LiveNBADataFetcher is None:
            return None

        try:
            fetcher = LiveNBADataFetcher()
            recent_stats = fetcher.get_recent_team_stats(team, games_count=10)

            if recent_stats and recent_stats.get('games_played', 0) > 0:
                # Convert live stats to model features
                return {
                    'avg_pts_last_10': recent_stats.get('avg_pts', 110.0),
                    'avg_pts_allowed_last_10': recent_stats.get('avg_pts_allowed', 108.0),
                    'avg_point_diff_last_10': recent_stats.get('avg_pts', 110.0) - recent_stats.get('avg_pts_allowed', 108.0),
                    'win_pct_last_10': recent_stats.get('win_pct', 0.5),
                    'win_pct_last_5': recent_stats.get('win_pct', 0.5),  # Use same as 10-game for now
                    'avg_point_diff_last_5': recent_stats.get('avg_pts', 110.0) - recent_stats.get('avg_pts_allowed', 108.0),
                    'rest_days': self._calculate_rest_days(team, game_date),
                    'game_number_in_season': self._estimate_game_number(game_date),
                    'season_win_pct': recent_stats.get('win_pct', 0.5),
                    'season_avg_pts': recent_stats.get('avg_pts', 112.0),
                    'season_avg_pts_allowed': recent_stats.get('avg_pts_allowed', 110.0),
                }
        except Exception:
            logger.exception(f"Error fetching real stats for {team}")

        return None

    def _get_historical_averages(self, team: str, opponent: str, is_home: bool) -> Dict:
        """Get historical averages for a team (realistic fallback, not random)."""

        # Key NBA team profiles (simplified)
        team_profiles = {
            'GSW': {'pts': 115.2, 'pts_allowed': 110.1, 'win_pct': 0.634},
            'BOS': {'pts': 117.9, 'pts_allowed': 111.6, 'win_pct': 0.622},
            'LAL': {'pts': 112.8, 'pts_allowed': 113.2, 'win_pct': 0.528},
            'MIA': {'pts': 110.9, 'pts_allowed': 107.8, 'win_pct': 0.583},
        }

        # Get team profile or use league averages
        profile = team_profiles.get(team, {'pts': 112.0, 'pts_allowed': 112.0, 'win_pct': 0.500})

        # Apply home court advantage
        home_boost = 2.5 if is_home else -2.5

        features = {
            'is_home': int(is_home),
            'avg_pts_last_10': profile['pts'] + home_boost,
            'avg_pts_allowed_last_10': profile['pts_allowed'] - (home_boost * 0.5),
            'avg_point_diff_last_10': (profile['pts'] - profile['pts_allowed']) + home_boost,
            'win_pct_last_10': min(0.95, max(0.05, profile['win_pct'] + (0.05 if is_home else -0.05))),
            'win_pct_last_5': min(0.95, max(0.05, profile['win_pct'] + (0.05 if is_home else -0.05))),
            'avg_point_diff_last_5': (profile['pts'] - profile['pts_allowed']) + home_boost,
            'rest_days': 2,
            'game_number_in_season': self._estimate_game_number(date.today()),
            'season_win_pct': profile['win_pct'],
            'season_avg_pts': profile['pts'],
            'season_avg_pts_allowed': profile['pts_allowed'],
        }

        return features

    def _create_minimal_features(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Legacy fallback for minimal feature generation without duplicate columns."""
        feature_columns = [
            'is_home', 'avg_pts_last_10', 'avg_pts_allowed_last_10',
            'avg_point_diff_last_10', 'win_pct_last_10', 'win_pct_last_5',
            'avg_point_diff_last_5', 'rest_days', 'game_number_in_season',
            'season_win_pct', 'season_avg_pts', 'season_avg_pts_allowed'
        ]

        feature_rows = []
        for _, game in games_df.iterrows():
            home_features = {
                'is_home': 1,
                'avg_pts_last_10': 112.0,
                'avg_pts_allowed_last_10': 110.0,
                'avg_point_diff_last_10': 2.0,
                'win_pct_last_10': 0.55,
                'win_pct_last_5': 0.55,
                'avg_point_diff_last_5': 2.0,
                'rest_days': 2,
                'game_number_in_season': 41,
                'season_win_pct': 0.55,
                'season_avg_pts': 112.0,
                'season_avg_pts_allowed': 110.0,
            }
            away_features = {
                'is_home': 0,
                'avg_pts_last_10': 110.0,
                'avg_pts_allowed_last_10': 112.0,
                'avg_point_diff_last_10': -2.0,
                'win_pct_last_10': 0.45,
                'win_pct_last_5': 0.45,
                'avg_point_diff_last_5': -2.0,
                'rest_days': 2,
                'game_number_in_season': 41,
                'season_win_pct': 0.45,
                'season_avg_pts': 110.0,
                'season_avg_pts_allowed': 112.0,
            }
            feature_rows.append(self._normalize_feature_row(home_features, feature_columns))
            feature_rows.append(self._normalize_feature_row(away_features, feature_columns))

        return pd.DataFrame(feature_rows, columns=feature_columns)

    def _calculate_rest_days(self, team: str, game_date: date) -> int:
        """Calculate rest days since last game (simplified)."""
        # Return typical NBA rest pattern (1-2 days most common)
        return 2  # Standard NBA rest days

    def _estimate_game_number(self, game_date: date) -> int:
        """Estimate game number in season based on date."""
        season_start = date(2024, 10, 15)  # Approximate season start
        
        if game_date >= season_start:
            days_into_season = (game_date - season_start).days
            # Approximate: 82 games over ~170 days (Oct-Apr)
            game_estimate = min(82, max(1, int(days_into_season * 82 / 170)))
            return game_estimate
        
        return 41  # Mid-season default

    def predict_games(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Make predictions for upcoming games."""

        # Prepare features
        features = self.prepare_prediction_features(games_df)

        # Make predictions
        probabilities = self.model.predict_proba(features)[:, 1]  # Probability of win
        predictions = self.model.predict(features)

        # Organize results
        results = []
        for i, (_, game) in enumerate(games_df.iterrows()):
            home_idx = i * 2
            away_idx = i * 2 + 1

            home_prob = probabilities[home_idx]
            away_prob = probabilities[away_idx]

            # Normalize probabilities to sum to 1
            total_prob = home_prob + away_prob
            if total_prob > 0:
                home_prob = home_prob / total_prob
                away_prob = away_prob / total_prob

            result = {
                'game_id': game['game_id'],
                'game_date': game['game_date'],
                'home_team': game['home_team'],
                'away_team': game['away_team'],
                'home_prob': home_prob,
                'away_prob': away_prob,
                'predicted_winner': game['home_team'] if home_prob > away_prob else game['away_team'],
                'confidence': max(home_prob, away_prob),
                'home_odds': game.get('home_odds', None),
                'away_odds': game.get('away_odds', None),
                # A fallback classifier predicts the base rate for every game; never bet on it.
                'model_is_fallback': bool(getattr(self, 'is_fallback', False)),
            }
            # Say where the team stats came from and how recent they are, so placeholder
            # or stale stats can be rejected before betting.
            feature_meta = getattr(self, '_feature_meta', None) or []
            if i < len(feature_meta):
                result.update(feature_meta[i])

            # Carry the odds quote time and source, and the game's start time, through
            # so stale odds and games already under way (live odds) can be rejected.
            for odds_column in ('odds_timestamp', 'odds_bookmaker', 'commence_time'):
                if odds_column in games_df.columns:
                    result[odds_column] = game.get(odds_column)
            if pd.isna(result.get('commence_time', pd.NaT)) and 'game_time' in games_df.columns:
                result['commence_time'] = pd.to_datetime(game.get('game_time'), utc=True, errors='coerce')
            results.append(result)

        predictions_df = pd.DataFrame(results)

        return predictions_df

    def calculate_betting_edges(self, predictions_df: pd.DataFrame,
                                model_weight: Optional[float] = None) -> pd.DataFrame:
        """Calculate betting edges from a blend of the model's and the market's probabilities.

        The market's probability is the bookmaker's price with its margin removed.
        The betting probability is ``model_weight`` x model + (1 - ``model_weight``)
        x market (``betting.model_weight`` in configs/model.yml), so a bet needs the
        model to disagree strongly with the market, and stakes reflect how much the
        model is trusted. The edge is that probability minus the price's implied
        probability (margin included), which the bet has to beat.

        ``home_prob``/``away_prob`` stay the model's own probabilities;
        ``home_bet_prob``/``away_bet_prob`` are the blended ones that get bet.
        """
        if model_weight is None:
            model_weight = _betting_config().get('model_weight', DEFAULT_MODEL_WEIGHT)
        model_weight = float(model_weight)
        if not 0 <= model_weight <= 1:
            raise ValueError(f"model_weight must be between 0 and 1, got {model_weight}")

        predictions_with_edges = predictions_df.copy()

        def _safe_implied_prob(odds: pd.Series) -> pd.Series:
            odds = pd.to_numeric(odds, errors='coerce')
            valid_mask = odds.notna() & (odds > 0)
            implied_prob = pd.Series(np.nan, index=odds.index, dtype=float)
            implied_prob.loc[valid_mask] = 1 / odds.loc[valid_mask]
            return implied_prob

        home_implied = _safe_implied_prob(predictions_with_edges['home_odds'])
        away_implied = _safe_implied_prob(predictions_with_edges['away_odds'])
        predictions_with_edges['home_implied_prob'] = home_implied
        predictions_with_edges['away_implied_prob'] = away_implied

        # Market probability without the bookmaker's margin (needs both sides).
        overround = home_implied + away_implied
        predictions_with_edges['home_market_prob'] = home_implied / overround
        predictions_with_edges['away_market_prob'] = away_implied / overround

        predictions_with_edges['model_weight'] = model_weight
        for side in ('home', 'away'):
            model_prob = pd.to_numeric(predictions_with_edges[f'{side}_prob'], errors='coerce').astype(float)
            market_prob = predictions_with_edges[f'{side}_market_prob']
            predictions_with_edges[f'{side}_bet_prob'] = (
                model_weight * model_prob + (1 - model_weight) * market_prob
            )
            predictions_with_edges[f'{side}_edge'] = (
                predictions_with_edges[f'{side}_bet_prob'] - predictions_with_edges[f'{side}_implied_prob']
            )

        comparison = predictions_with_edges['home_edge'].gt(predictions_with_edges['away_edge'])
        comparison = comparison.fillna(False)

        predictions_with_edges['best_bet_team'] = np.where(
            comparison,
            predictions_with_edges['home_team'],
            predictions_with_edges['away_team']
        )

        predictions_with_edges['best_bet_edge'] = np.maximum(
            predictions_with_edges['home_edge'],
            predictions_with_edges['away_edge']
        )

        predictions_with_edges['best_bet_prob'] = np.where(
            comparison,
            predictions_with_edges['home_bet_prob'],
            predictions_with_edges['away_bet_prob']
        )
        predictions_with_edges['best_bet_model_prob'] = np.where(
            comparison,
            predictions_with_edges['home_prob'],
            predictions_with_edges['away_prob']
        )

        predictions_with_edges['best_bet_odds'] = np.where(
            comparison,
            predictions_with_edges['home_odds'],
            predictions_with_edges['away_odds']
        )

        return predictions_with_edges

    def save_predictions(self, predictions_df: pd.DataFrame, target_date: date = None) -> Path:
        """Save predictions to file."""
        if target_date is None:
            target_date = date.today()

        predictions_dir = self.project_root / "data" / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        filename = f"predictions_{target_date.strftime('%Y%m%d')}.csv"
        filepath = predictions_dir / filename

        predictions_df.to_csv(filepath, index=False)

        return filepath


def predict_daily_games(target_date: date = None) -> pd.DataFrame:
    """Main function to predict daily games."""
    if target_date is None:
        target_date = date.today()

    logger.info("%s", "=" * 80)
    logger.info("NBA DAILY PREDICTIONS - %s", target_date)
    logger.info("%s", "=" * 80)

    # Initialize predictor
    predictor = NBAPredictor()

    # Get upcoming games
    games = predictor.get_upcoming_games(target_date)

    if games.empty:
        logger.info("No games found for prediction")
        return pd.DataFrame()

    # Make predictions
    predictions = predictor.predict_games(games)

    # Calculate betting edges
    predictions_with_edges = predictor.calculate_betting_edges(predictions)

    # Save predictions
    predictor.save_predictions(predictions_with_edges, target_date)

    logger.info("%s", "=" * 80)
    logger.info("DAILY PREDICTIONS COMPLETED")
    logger.info("%s", "=" * 80)

    return predictions_with_edges


if __name__ == "__main__":
    predictions = predict_daily_games()
    logger.info("%s", predictions[['home_team', 'away_team', 'predicted_winner', 'confidence', 'best_bet_edge']].head())
