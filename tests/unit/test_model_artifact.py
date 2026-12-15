"""
End-to-end checks that training produces a real, loadable model artifact.

Uses synthetic features and a temporary model directory, so no network access
or Kaggle data is needed.
"""

import shutil
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from models.train_model import NBAModelTrainer  # noqa: E402
from predict.predict_games import NBAPredictor  # noqa: E402

FEATURES = ['is_home', 'avg_point_diff_last_10', 'win_pct_last_10', 'rest_days']


def _synthetic_features(n_dates: int = 50, games_per_date: int = 4, seed: int = 7) -> pd.DataFrame:
    """Two rows per game (home and away) with opposite results and a learnable signal."""
    rng = np.random.default_rng(seed)
    rows = []
    start = date(2023, 10, 24)
    for day in range(n_dates):
        game_date = start + timedelta(days=day)
        for game in range(games_per_date):
            game_id = f"g{day:03d}_{game}"
            home_strength = rng.normal(0, 5)
            home_wins = bool(home_strength + 2 + rng.normal(0, 4) > 0)
            for is_home, strength, won in ((True, home_strength, home_wins),
                                           (False, -home_strength, not home_wins)):
                rows.append({
                    'game_id': game_id,
                    'game_date': game_date,
                    'team_name': f"T{game}{'H' if is_home else 'A'}",
                    'opponent': f"T{game}{'A' if is_home else 'H'}",
                    'venue': 'home' if is_home else 'away',
                    'is_home': is_home,
                    'target_win': won,
                    'avg_point_diff_last_10': strength + rng.normal(0, 1),
                    'win_pct_last_10': float(np.clip(0.5 + strength / 20 + rng.normal(0, 0.05), 0, 1)),
                    'rest_days': float(rng.integers(1, 4)),
                })
    return pd.DataFrame(rows)


def _games(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame([
        {'game_id': f'live_{i}', 'game_date': date(2026, 1, 10), 'home_team': home,
         'away_team': away, 'home_odds': 1.9, 'away_odds': 1.9}
        for i, (home, away) in enumerate([('LAL', 'BOS'), ('GSW', 'MIA'), ('NYK', 'DEN')][:n])
    ])


def _new_trainer(model_dir: Path) -> NBAModelTrainer:
    trainer = NBAModelTrainer(config={})
    trainer.project_root = model_dir
    trainer.model_dir = model_dir
    return trainer


@pytest.fixture(scope="module")
def trained_model_dir(tmp_path_factory):
    """Train once on synthetic data and save artifacts to a temporary directory."""
    model_dir = tmp_path_factory.mktemp("models")
    trainer = _new_trainer(model_dir)
    df = _synthetic_features()
    X, y = trainer.prepare_training_data(df)
    metrics = trainer.train_model(X, y, df, use_temporal_split=True)
    trainer.save_model(metrics)
    return model_dir


@pytest.fixture
def offline_predictor_data():
    """Use deterministic historical-average team features instead of live data."""
    with patch('predict.predict_games.LiveNBADataFetcher', None):
        yield


def _final_step(model):
    return model.steps[-1][1] if hasattr(model, 'steps') else model


def test_training_writes_verified_latest_artifact(trained_model_dir):
    latest = trained_model_dir / "nba_model_latest.joblib"
    assert latest.exists()
    assert (trained_model_dir / "nba_model_latest_metadata.yml").exists()
    assert not (trained_model_dir / "nba_model_latest.joblib.tmp").exists()

    model = joblib.load(latest)
    assert hasattr(model, 'predict_proba')
    assert not isinstance(_final_step(model), DummyClassifier)


def test_saved_artifact_loads_without_fallback(trained_model_dir, offline_predictor_data):
    predictor = NBAPredictor(model_path=trained_model_dir / "nba_model_latest.joblib")

    assert predictor.is_fallback is False
    assert not isinstance(_final_step(predictor.model), DummyClassifier)
    assert predictor.metadata.get('model_name') in {'logistic_regression', 'gradient_boosting', 'random_forest'}
    assert predictor.feature_columns == FEATURES


def test_saved_artifact_returns_valid_probabilities(trained_model_dir, offline_predictor_data):
    predictor = NBAPredictor(model_path=trained_model_dir / "nba_model_latest.joblib")
    games = _games()

    features = predictor.prepare_prediction_features(games)
    probabilities = predictor.model.predict_proba(features)

    assert probabilities.shape == (2 * len(games), 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    predictions = predictor.predict_games(games)
    assert len(predictions) == len(games)
    assert np.allclose(predictions['home_prob'] + predictions['away_prob'], 1.0)


def test_tampered_artifact_falls_back(trained_model_dir, tmp_path, offline_predictor_data):
    for name in ("nba_model_latest.joblib", "nba_model_latest_metadata.yml"):
        shutil.copy(trained_model_dir / name, tmp_path / name)
    with open(tmp_path / "nba_model_latest.joblib", 'ab') as artifact:
        artifact.write(b"tampered")

    predictor = NBAPredictor(model_path=tmp_path / "nba_model_latest.joblib")

    assert predictor.is_fallback is True
    assert isinstance(predictor.model, DummyClassifier)


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        NBAPredictor(model_path=tmp_path / "nba_model_latest.joblib")


@pytest.mark.parametrize("bad_model", [
    {'kind': 'dummy-model'},
    DummyClassifier(strategy='prior').fit([[0], [1]], [0, 1]),
    LogisticRegression(),  # unfitted
])
def test_save_model_rejects_placeholder_models(tmp_path, bad_model):
    trainer = _new_trainer(tmp_path)
    trainer.model = bad_model
    trainer.feature_columns = ['is_home']

    with pytest.raises(ValueError):
        trainer.save_model({'test_accuracy': 0.5})

    assert not list(tmp_path.glob("*.joblib"))
    assert not list(tmp_path.glob("*_metadata.yml"))


def test_save_model_refuses_artifact_that_reloads_differently(tmp_path):
    trainer = _new_trainer(tmp_path)
    X = pd.DataFrame({'is_home': [0, 1, 0, 1], 'rest_days': [1.0, 2.0, 3.0, 1.0]})
    y = pd.Series([0, 1, 0, 1])
    trainer.model = LogisticRegression().fit(X, y)
    trainer.feature_columns = list(X.columns)
    trainer._verification_rows = X

    different = LogisticRegression().fit(X, 1 - y)
    with patch('models.train_model.joblib.load', return_value=different):
        with pytest.raises(ValueError, match="differ"):
            trainer.save_model({'test_accuracy': 0.5})

    assert not (tmp_path / "nba_model_latest.joblib").exists()
    assert not list(tmp_path.glob("*.joblib"))
