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


# --- Probability quality (Brier score, log loss, calibration) ---

PROBABILITY_KEYS = [
    'test_brier', 'test_log_loss', 'baseline_brier', 'baseline_log_loss',
    'cv_log_loss_mean', 'cv_log_loss_std', 'test_accuracy',
]


def _saved_metrics(model_dir: Path) -> dict:
    """Read metrics back from the saved YAML, proving they serialize cleanly."""
    import yaml

    with open(model_dir / "nba_model_latest_metadata.yml", encoding='utf-8') as metadata_file:
        return yaml.safe_load(metadata_file)['metrics']


def test_probability_metrics_are_recorded_and_finite(trained_model_dir):
    metrics = _saved_metrics(trained_model_dir)

    for key in PROBABILITY_KEYS:
        assert key in metrics, key
        assert np.isfinite(metrics[key]), key
    assert 0.0 <= metrics['test_brier'] <= 1.0
    assert 0.0 <= metrics['baseline_brier'] <= 1.0
    assert metrics['test_log_loss'] > 0
    assert isinstance(metrics['passes_probability_gate'], bool)


def test_calibration_bins_are_consistent(trained_model_dir):
    metrics = _saved_metrics(trained_model_dir)
    calibration = metrics['calibration']

    lengths = {len(calibration[key]) for key in ('mean_predicted', 'observed_rate', 'count')}
    assert len(lengths) == 1 and lengths.pop() > 0
    assert sum(calibration['count']) == metrics['n_test_samples']
    assert all(0.0 <= value <= 1.0 for value in calibration['mean_predicted'] + calibration['observed_rate'])


def test_test_window_is_after_training_window(trained_model_dir):
    metrics = _saved_metrics(trained_model_dir)

    assert metrics['train_end_date'] < metrics['test_start_date'] <= metrics['test_end_date']


def test_probability_gate_passes_with_real_signal(trained_model_dir):
    metrics = _saved_metrics(trained_model_dir)

    assert metrics['passes_probability_gate'] is True
    assert metrics['test_brier'] < metrics['baseline_brier']
    assert metrics['test_log_loss'] < metrics['baseline_log_loss']


def _gate(test_probs, y_test, y_train=(0, 1) * 50):
    return NBAModelTrainer._probability_metrics(
        pd.Series(y_train), pd.Series(y_test), np.asarray(test_probs, dtype=float)
    )


def test_probability_gate_fails_when_only_matching_baseline():
    y_test = [0, 1] * 40
    metrics = _gate([0.5] * len(y_test), y_test)

    assert metrics['test_brier'] == pytest.approx(metrics['baseline_brier'])
    assert metrics['passes_probability_gate'] is False


def test_probability_gate_fails_for_uninformative_probabilities():
    rng = np.random.default_rng(0)
    y_test = rng.integers(0, 2, 400)
    metrics = _gate(rng.random(400), y_test)

    assert metrics['test_brier'] > metrics['baseline_brier']
    assert metrics['passes_probability_gate'] is False


def test_probability_gate_passes_for_informative_probabilities():
    y_test = [0, 1] * 40
    metrics = _gate([0.3, 0.7] * 40, y_test)

    assert metrics['passes_probability_gate'] is True
    assert metrics['calibration']['count'] == [40, 40]
