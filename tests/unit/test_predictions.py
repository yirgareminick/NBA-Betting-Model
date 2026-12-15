"""
Unit Tests for Prediction System

Tests for the NBA game prediction and model loading functionality.
"""

import unittest
import tempfile
import pandas as pd
import numpy as np
import polars as pl
import yaml
import sys
from pathlib import Path
from datetime import date
from unittest.mock import Mock, patch, MagicMock

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from predict.predict_games import NBAPredictor, predict_daily_games
from models.train_model import NBAModelTrainer
from features.build_features import FeatureEngineer


class TestNBAPredictor(unittest.TestCase):
    """Test cases for NBA prediction functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.project_root = Path(__file__).parent.parent.parent
    
    @patch('predict.predict_games.joblib.load')
    @patch('predict.predict_games.yaml.safe_load')
    @patch('builtins.open')
    @patch('pathlib.Path.exists', return_value=True)
    def test_predictor_initialization_with_mock_model(self, mock_exists, mock_open, mock_yaml, mock_joblib):
        """Test predictor initialization with mocked model."""
        # Mock the model and metadata
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1, 0])
        mock_model.predict_proba.return_value = np.array([[0.4, 0.6], [0.7, 0.3]])
        
        mock_metadata = {
            'created_at': '2024-01-01T00:00:00',
            'metrics': {'test_accuracy': 0.65},
            'feature_columns': ['feature1', 'feature2', 'is_home']
        }
        
        mock_joblib.return_value = mock_model
        mock_yaml.return_value = mock_metadata
        
        # Test initialization
        predictor = NBAPredictor()
        
        self.assertIsNotNone(predictor.model)
        self.assertEqual(predictor.feature_columns, ['feature1', 'feature2', 'is_home'])

    @patch('predict.predict_games.joblib.load')
    @patch('predict.predict_games.yaml.safe_load')
    @patch('builtins.open')
    @patch('pathlib.Path.exists', return_value=True)
    def test_predictor_uses_fallback_model_for_dummy_artifact(self, mock_exists, mock_open, mock_yaml, mock_joblib):
        """A stale or placeholder model artifact should not crash prediction startup."""
        mock_joblib.return_value = {'kind': 'dummy-model'}
        mock_yaml.return_value = {'feature_columns': ['is_home', 'avg_pts_last_10']}

        predictor = NBAPredictor()

        self.assertTrue(hasattr(predictor.model, 'predict_proba'))
        self.assertTrue(hasattr(predictor.model, 'predict'))
        self.assertEqual(predictor.feature_columns, ['is_home', 'avg_pts_last_10'])

    @patch('predict.predict_games.joblib.load')
    @patch('predict.predict_games.yaml.safe_load')
    @patch('builtins.open')
    @patch('pathlib.Path.exists', return_value=True)
    def test_predictor_uses_matching_metadata_for_custom_model_path(self, mock_exists, mock_open, mock_yaml, mock_joblib):
        """Custom model paths should resolve to their matching metadata file."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1, 0])
        mock_model.predict_proba.return_value = np.array([[0.4, 0.6], [0.7, 0.3]])

        mock_joblib.return_value = mock_model
        mock_yaml.return_value = {'feature_columns': ['feature1', 'feature2', 'is_home']}

        custom_model_path = self.project_root / 'models' / 'nba_model_random_forest_20251116_110515.joblib'
        predictor = NBAPredictor(model_path=custom_model_path)

        expected_metadata_path = self.project_root / 'models' / 'nba_model_random_forest_20251116_110515_metadata.yml'
        self.assertEqual(predictor.metadata_path, expected_metadata_path)

    @patch('predict.predict_games.joblib.load')
    @patch('predict.predict_games.yaml.safe_load')
    @patch('builtins.open')
    @patch('pathlib.Path.exists', return_value=True)
    def test_predictor_fallback_model_returns_two_class_probabilities(self, mock_exists, mock_open, mock_yaml, mock_joblib):
        """Fallback classifiers must emit a proper two-column probability matrix for the prediction pipeline."""
        mock_joblib.return_value = {'kind': 'dummy-model'}
        mock_yaml.return_value = {'feature_columns': ['is_home', 'avg_pts_last_10']}

        predictor = NBAPredictor()
        games_df = pd.DataFrame([
            {'game_id': 'g1', 'game_date': date.today(), 'home_team': 'LAL', 'away_team': 'BOS', 'home_odds': 1.8, 'away_odds': 2.0},
            {'game_id': 'g2', 'game_date': date.today(), 'home_team': 'GSW', 'away_team': 'PHX', 'home_odds': 2.1, 'away_odds': 1.75},
        ])

        predictions = predictor.predict_games(games_df)

        self.assertIn('home_prob', predictions.columns)
        self.assertIn('away_prob', predictions.columns)
        self.assertTrue(np.allclose(predictions['home_prob'] + predictions['away_prob'], 1.0))
        self.assertTrue(np.all((predictions[['home_prob', 'away_prob']] >= 0).to_numpy()))

    def test_get_upcoming_games(self):
        """Test upcoming games generation."""
        # Create predictor without loading actual model
        predictor = NBAPredictor.__new__(NBAPredictor)
        predictor.project_root = self.project_root
        
        games = predictor.get_upcoming_games()
        
        # Should return DataFrame with required columns
        self.assertIsInstance(games, pd.DataFrame)
        required_columns = ['game_id', 'game_date', 'home_team', 'away_team', 'home_odds', 'away_odds']
        for col in required_columns:
            self.assertIn(col, games.columns)
        
        # Should have at least some sample games
        self.assertGreater(len(games), 0)
    
    def test_build_team_features(self):
        """Test team feature building."""
        predictor = NBAPredictor.__new__(NBAPredictor)
        # Use realistic feature columns that match actual implementation
        predictor.feature_columns = [
            'is_home', 'avg_pts_last_10', 'avg_pts_allowed_last_10',
            'rest_days', 'season_win_pct'
        ]
        
        features = predictor._build_team_features('LAL', 'BOS', True, date.today())
        
        # Should return dictionary with features
        self.assertIsInstance(features, dict)
        self.assertIn('is_home', features)
        self.assertEqual(features['is_home'], 1)  # Home team should be 1
        
        # Away team test
        away_features = predictor._build_team_features('BOS', 'LAL', False, date.today())
        self.assertEqual(away_features['is_home'], 0)  # Away team should be 0
    
    @patch('predict.predict_games.NBAPredictor._load_model')
    def test_prepare_prediction_features(self, mock_load_model):
        """Test prediction feature preparation."""
        # Mock the model loading
        mock_load_model.return_value = None
        
        predictor = NBAPredictor()
        # Use feature columns that match the actual feature generation
        predictor.feature_columns = [
            'is_home', 'avg_pts_last_10', 'avg_pts_allowed_last_10',
            'avg_point_diff_last_10', 'win_pct_last_10', 'win_pct_last_5',
            'avg_point_diff_last_5', 'rest_days', 'game_number_in_season',
            'season_win_pct', 'season_avg_pts', 'season_avg_pts_allowed'
        ]
        
        # Sample games data
        games_df = pd.DataFrame({
            'game_id': ['game1'],
            'game_date': [date.today()],
            'home_team': ['LAL'],
            'away_team': ['BOS'],
            'home_odds': [1.8],
            'away_odds': [2.0]
        })
        
        features = predictor.prepare_prediction_features(games_df)
        
        # Should return DataFrame with correct structure
        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(len(features), 2)  # One row per team
        
        # Should have all required feature columns
        for col in predictor.feature_columns:
            self.assertIn(col, features.columns)

    def test_prepare_training_data_has_unique_feature_columns(self):
        """Training features must not duplicate 'is_home' or any other column."""
        trainer = NBAModelTrainer.__new__(NBAModelTrainer)
        df = pd.DataFrame({
            'game_id': [1, 2],
            'game_date': [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02')],
            'team_name': ['LAL', 'BOS'],
            'opponent': ['BOS', 'LAL'],
            'target_win': [1, 0],
            'venue': ['home', 'away'],
            'is_home': [True, False],
            'avg_pts_last_10': [110.0, 112.0],
            'avg_pts_allowed_last_10': [108.0, 109.0],
            'rest_days': [2, 1],
            'season_win_pct': [0.55, 0.50],
        })

        X, y = trainer.prepare_training_data(df)

        self.assertEqual(X.columns.tolist().count('is_home'), 1)
        self.assertEqual(len(X.columns), len(set(X.columns)))
        self.assertEqual(len(y), len(df))

    def test_prepare_training_data_preserves_missing_values_for_fold_local_imputation(self):
        """Missing features must not be imputed using values from future rows."""
        trainer = NBAModelTrainer.__new__(NBAModelTrainer)
        df = pd.DataFrame({
            'game_id': [1, 2, 3],
            'game_date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03']),
            'target_win': [1, 0, 1],
            'avg_pts_last_10': [100.0, np.nan, 200.0],
        })

        X, _ = trainer.prepare_training_data(df)

        self.assertTrue(pd.isna(X.loc[1, 'avg_pts_last_10']))

    def test_temporal_cv_keeps_same_date_rows_together_and_in_future_validation(self):
        """Temporal folds must not divide games sharing a date across train and validation."""
        dates = pd.Series(pd.to_datetime([
            '2024-01-01', '2024-01-01', '2024-01-02', '2024-01-02',
            '2024-01-03', '2024-01-03', '2024-01-04', '2024-01-04',
            '2024-01-05', '2024-01-05', '2024-01-06', '2024-01-06',
        ]))

        for train_idx, validation_idx in NBAModelTrainer._chronological_cv_splits(dates):
            train_dates = dates.iloc[train_idx]
            validation_dates = dates.iloc[validation_idx]
            self.assertLess(train_dates.max(), validation_dates.min())
            self.assertEqual(len(train_dates.unique()), train_dates.nunique())


class TestFeatureEngineerScoreParsing(unittest.TestCase):
    def test_load_games_data_accepts_decimal_formatted_integer_scores(self):
        """CSV scores such as 96.0 should load and become integer score columns."""
        engineer = FeatureEngineer.__new__(FeatureEngineer)
        with tempfile.TemporaryDirectory() as temporary_dir:
            games_path = Path(temporary_dir) / 'games.csv'
            games_path.write_text(
                'game_id,game_date,pts_home,pts_away,season,team_name_home,team_name_away\n'
                'g1,2024-01-01,96.0,94.0,2024,Lakers,Celtics\n',
                encoding='utf-8',
            )
            engineer.data_paths = {'games': games_path}

            games = engineer.load_games_data()

        self.assertEqual(games.get_column('pts_home').to_list(), [96])
        self.assertEqual(games.get_column('pts_away').to_list(), [94])
        self.assertEqual(games.get_column('home_win').to_list(), [True])

    def test_load_games_data_rejects_non_integer_scores(self):
        """Decimal values that are not whole points should fail rather than truncate."""
        engineer = FeatureEngineer.__new__(FeatureEngineer)
        with tempfile.TemporaryDirectory() as temporary_dir:
            games_path = Path(temporary_dir) / 'games.csv'
            games_path.write_text(
                'game_id,game_date,pts_home,pts_away,season,team_name_home,team_name_away\n'
                'g1,2024-01-01,96.5,94.0,2024,Lakers,Celtics\n',
                encoding='utf-8',
            )
            engineer.data_paths = {'games': games_path}

            with self.assertRaisesRegex(ValueError, 'non-integer scores'):
                engineer.load_games_data()

    def test_prepare_prediction_features_uses_model_schema_with_unique_columns(self):
        """Prediction input must match the saved model schema exactly and avoid duplicate columns."""
        predictor = NBAPredictor.__new__(NBAPredictor)
        predictor.feature_columns = [
            'is_home', 'avg_pts_last_10', 'avg_pts_allowed_last_10',
            'avg_point_diff_last_10', 'win_pct_last_10', 'win_pct_last_5',
            'avg_point_diff_last_5', 'rest_days', 'game_number_in_season',
            'season_win_pct', 'season_avg_pts', 'season_avg_pts_allowed'
        ]

        games_df = pd.DataFrame({
            'game_id': ['game1'],
            'game_date': [date.today()],
            'home_team': ['LAL'],
            'away_team': ['BOS'],
            'home_odds': [1.8],
            'away_odds': [2.0],
        })

        features = predictor.prepare_prediction_features(games_df)

        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(features.columns.tolist(), predictor.feature_columns)
        self.assertEqual(features.columns.tolist().count('is_home'), 1)
        self.assertEqual(len(features), 2)

    def test_save_model_writes_matching_sha256(self):
        """Saved metadata should include a checksum for the model file it points to."""
        from sklearn.linear_model import LogisticRegression

        trainer = NBAModelTrainer.__new__(NBAModelTrainer)
        X = pd.DataFrame({'is_home': [0, 1, 0, 1], 'avg_pts_last_10': [100.0, 112.0, 104.0, 118.0]})
        trainer.model = LogisticRegression().fit(X, [0, 1, 0, 1])
        trainer.feature_columns = ['is_home', 'avg_pts_last_10']
        with tempfile.TemporaryDirectory() as temporary_dir:
            trainer.model_dir = Path(temporary_dir)
            model_path, metadata_path = trainer.save_model({'test_accuracy': 0.5})

            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = yaml.safe_load(f)

            self.assertIn('model_sha256', metadata)
            self.assertEqual(len(metadata['model_sha256']), 64)
            self.assertTrue(model_path.exists())


class TestPredictDailyGames(unittest.TestCase):
    def test_calculate_betting_edges_handles_missing_odds(self):
        """Missing odds should not crash edge calculations."""
        predictor = NBAPredictor.__new__(NBAPredictor)
        predictions_df = pd.DataFrame({
            'game_id': ['game1'],
            'game_date': [date.today()],
            'home_team': ['LAL'],
            'away_team': ['BOS'],
            'home_prob': [0.6],
            'away_prob': [0.4],
            'home_odds': [None],
            'away_odds': [2.0],
        })

        result = predictor.calculate_betting_edges(predictions_df)

        self.assertTrue(pd.isna(result.loc[0, 'home_implied_prob']))
        self.assertTrue(pd.isna(result.loc[0, 'home_edge']))

    """Test cases for daily game prediction function."""
    
    @patch('predict.predict_games.NBAPredictor')
    def test_predict_daily_games_no_games(self, mock_predictor_class):
        """Test prediction when no games are available."""
        mock_predictor = Mock()
        mock_predictor.get_upcoming_games.return_value = pd.DataFrame()
        mock_predictor_class.return_value = mock_predictor
        
        result = predict_daily_games()
        
        # Should return empty DataFrame
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 0)
    
    @patch('predict.predict_games.NBAPredictor')
    def test_predict_daily_games_with_games(self, mock_predictor_class):
        """Test prediction with available games."""
        # Mock upcoming games
        mock_games = pd.DataFrame({
            'game_id': ['game1', 'game2'],
            'game_date': [date.today(), date.today()],
            'home_team': ['LAL', 'GSW'],
            'away_team': ['BOS', 'PHX'],
            'home_odds': [1.8, 2.1],
            'away_odds': [2.0, 1.75]
        })
        
        # Mock predictions
        mock_predictions = pd.DataFrame({
            'game_id': ['game1', 'game2'],
            'game_date': [date.today(), date.today()],
            'home_team': ['LAL', 'GSW'],
            'away_team': ['BOS', 'PHX'],
            'home_prob': [0.6, 0.55],
            'away_prob': [0.4, 0.45],
            'predicted_winner': ['LAL', 'GSW'],
            'confidence': [0.6, 0.55],
            'home_odds': [1.8, 2.1],
            'away_odds': [2.0, 1.75],
            'home_implied_prob': [0.556, 0.476],
            'away_implied_prob': [0.5, 0.571],
            'home_edge': [0.044, 0.074],
            'away_edge': [-0.1, -0.121],
            'best_bet_team': ['LAL', 'GSW'],
            'best_bet_edge': [0.044, 0.074],
            'best_bet_prob': [0.6, 0.55],
            'best_bet_odds': [1.8, 2.1]
        })
        
        mock_predictor = Mock()
        mock_predictor.get_upcoming_games.return_value = mock_games
        mock_predictor.predict_games.return_value = mock_predictions
        mock_predictor.calculate_betting_edges.return_value = mock_predictions
        mock_predictor.save_predictions.return_value = Path("/tmp/predictions.csv")
        mock_predictor_class.return_value = mock_predictor
        
        result = predict_daily_games()
        
        # Should return predictions DataFrame
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 2)
        
        # Should have required columns
        required_columns = ['game_id', 'home_team', 'away_team', 'predicted_winner', 'confidence']
        for col in required_columns:
            self.assertIn(col, result.columns)


class TestIntegrationPredict(unittest.TestCase):
    """Integration tests for prediction components."""
    
    def test_feature_consistency(self):
        """Test that feature generation is consistent."""
        predictor = NBAPredictor.__new__(NBAPredictor)
        predictor.feature_columns = ['is_home', 'team_points_avg', 'feature_1']
        
        # Generate features multiple times
        features1 = predictor._build_team_features('LAL', 'BOS', True, date.today())
        features2 = predictor._build_team_features('LAL', 'BOS', True, date.today())
        
        # Should have same structure
        self.assertEqual(set(features1.keys()), set(features2.keys()))
        
        # is_home should be consistent
        self.assertEqual(features1['is_home'], features2['is_home'])
    
    def test_prediction_data_types(self):
        """Test that predictions have correct data types."""
        # This would test actual prediction output if we had a real model
        sample_prediction = {
            'game_id': 'test_game',
            'home_prob': 0.65,
            'away_prob': 0.35,
            'confidence': 0.65,
            'best_bet_edge': 0.05
        }
        
        # Test data type expectations
        self.assertIsInstance(sample_prediction['home_prob'], (int, float))
        self.assertIsInstance(sample_prediction['away_prob'], (int, float))
        self.assertIsInstance(sample_prediction['confidence'], (int, float))
        
        # Probabilities should sum to approximately 1
        prob_sum = sample_prediction['home_prob'] + sample_prediction['away_prob']
        self.assertAlmostEqual(prob_sum, 1.0, places=2)


if __name__ == '__main__':
    # Run the tests
    unittest.main(verbosity=2)
