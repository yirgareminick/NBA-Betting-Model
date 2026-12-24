"""
Simple model training placeholder for NBA betting prediction.

This is a basic implementation to complete the pipeline.
In production, this would be replaced with more sophisticated ML models.
"""

import hashlib
import logging
import os
import polars as pl
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, TimeSeriesSplit
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
import joblib
import yaml
import warnings

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


class NBAModelTrainer:
    """Simple NBA betting model trainer."""

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.model = None
        self.feature_columns = None
        self.project_root = Path(__file__).parent.parent.parent
        self.model_dir = self.project_root / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def load_features(self) -> pd.DataFrame:
        """Load processed features from parquet file."""
        features_file = self.project_root / "data" / "processed" / "nba_features.parquet"

        if not features_file.exists():
            raise FileNotFoundError(f"Features file not found: {features_file}")

        df = pl.read_parquet(features_file).to_pandas()
        logger.info("✓ Features: %s records", len(df))
        return df

    def prepare_training_data(self, df: pd.DataFrame) -> tuple:
        """Prepare features and target for model training."""


        # Select feature columns (exclude metadata and target)
        exclude_cols = ['game_id', 'game_date', 'team_name', 'opponent', 'target_win', 'venue']
        candidate_features = [col for col in df.columns if col not in exclude_cols]

        # Only include numeric columns while preserving order and removing duplicates
        numeric_features = []
        for col in candidate_features:
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_features.append(col)

        self.feature_columns = list(dict.fromkeys(numeric_features))

        # Handle the boolean 'is_home' column separately if it exists, without duplicating it
        if 'is_home' in df.columns and 'is_home' not in self.feature_columns:
            self.feature_columns.append('is_home')

        # Prepare features and target
        X = df[self.feature_columns].copy()
        y = df['target_win'].copy()

        # Convert boolean columns to numeric
        for col in X.select_dtypes(include=['bool']).columns:
            X[col] = X[col].astype(int)

        # Convert infinities to missing values; imputation belongs inside each
        # training fold and is performed by the model pipeline.
        X = X.replace([np.inf, -np.inf], np.nan)

        logger.info("✓ Prepared: %s features, %s samples", len(self.feature_columns), len(X))

        return X, y

    @staticmethod
    def _chronological_cv_splits(dates: pd.Series, max_splits: int = 3) -> list:
        """Build expanding-window folds without splitting rows from the same date."""
        date_values = pd.to_datetime(dates, errors='coerce')
        if date_values.isna().any():
            raise ValueError("game_date contains missing or invalid dates")

        unique_dates = pd.Index(date_values.unique()).sort_values()
        n_splits = min(max_splits, len(unique_dates) - 1)
        if n_splits < 2:
            raise ValueError("At least three unique game dates are required for temporal CV")

        date_splitter = TimeSeriesSplit(n_splits=n_splits)
        row_dates = date_values.reset_index(drop=True)
        splits = []
        for train_date_idx, validation_date_idx in date_splitter.split(unique_dates):
            train_dates = unique_dates[train_date_idx]
            validation_dates = unique_dates[validation_date_idx]
            train_rows = np.flatnonzero(row_dates.isin(train_dates).to_numpy())
            validation_rows = np.flatnonzero(row_dates.isin(validation_dates).to_numpy())
            splits.append((train_rows, validation_rows))
        return splits

    def train_model(self, X: pd.DataFrame, y: pd.Series, df: pd.DataFrame = None,
                   use_temporal_split: bool = True) -> dict:
        """Train the best-performing model and return metrics with proper temporal validation."""

        X = X.copy()
        y = y.copy()

        temporal = use_temporal_split and df is not None and 'game_date' in df.columns
        if len(X) != len(y) or (df is not None and len(df) != len(X)):
            raise ValueError("X, y, and df must contain the same number of rows")

        if temporal:
            dates = pd.to_datetime(df['game_date'], errors='coerce')
            if dates.isna().any():
                raise ValueError("game_date contains missing or invalid dates")
            order = np.argsort(dates.to_numpy(), kind='stable')
            X = X.iloc[order].reset_index(drop=True)
            y = y.iloc[order].reset_index(drop=True)
            dates = dates.iloc[order].reset_index(drop=True)

        if temporal:
            logger.info("📅 Using temporal train/test split...")
            unique_dates = pd.Index(dates.unique()).sort_values()
            if len(unique_dates) < 2:
                raise ValueError("At least two unique game dates are required for temporal split")
            split_date_idx = min(max(1, int(len(unique_dates) * 0.8)), len(unique_dates) - 1)
            test_start_date = unique_dates[split_date_idx]
            train_mask = dates < test_start_date
            test_mask = ~train_mask

            X_train, X_test = X.loc[train_mask].copy(), X.loc[test_mask].copy()
            y_train, y_test = y.loc[train_mask].copy(), y.loc[test_mask].copy()

            train_dates = dates.loc[train_mask]
            test_dates = dates.loc[test_mask]
            logger.info("   Train: %s games (%s to %s)", len(X_train), train_dates.min().date(), train_dates.max().date())
            logger.info("   Test:  %s games (%s to %s)", len(X_test), test_dates.min().date(), test_dates.max().date())
        else:
            logger.warning("⚠️  Using random train/test split (may cause data leakage)")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

        candidate_models = {
            'logistic_regression': LogisticRegression(
                max_iter=2000,
                class_weight='balanced',
                solver='lbfgs'
            ),
            'gradient_boosting': GradientBoostingClassifier(
                random_state=42
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                class_weight='balanced_subsample',
                random_state=42,
                n_jobs=-1
            )
        }

        def build_pipeline(model):
            return Pipeline([
                ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                ('model', model),
            ])

        best_name = None
        best_pipeline = None
        best_cv_mean = -np.inf

        for name, model in candidate_models.items():
            pipeline = build_pipeline(model)
            cv = self._chronological_cv_splits(train_dates) if temporal else 3
            # Select on probability quality (log loss), not on accuracy.
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='neg_log_loss')
            mean_score = float(cv_scores.mean())
            logger.info("📊 %s CV log loss: %.4f", name, -mean_score)
            if mean_score > best_cv_mean:
                best_cv_mean = mean_score
                best_name = name
                best_pipeline = pipeline

        if best_pipeline is None:
            raise ValueError("No candidate models were available for training")

        self.model = best_pipeline
        self.model.fit(X_train, y_train)
        self._validate_estimator(self.model)
        # Keep a few rows to prove the saved artifact reloads and predicts identically.
        self._verification_rows = X_train.head(5).copy()

        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        cv = self._chronological_cv_splits(train_dates) if temporal else 3
        cv_results = cross_validate(
            self.model, X_train, y_train, cv=cv,
            scoring={'accuracy': 'accuracy', 'neg_log_loss': 'neg_log_loss'},
        )
        cv_accuracy = cv_results['test_accuracy']
        cv_log_loss = -cv_results['test_neg_log_loss']

        metrics = {
            'train_accuracy': float(train_score),
            'test_accuracy': float(test_score),
            'cv_mean': float(cv_accuracy.mean()),
            'cv_std': float(cv_accuracy.std()),
            'cv_log_loss_mean': float(cv_log_loss.mean()),
            'cv_log_loss_std': float(cv_log_loss.std()),
            'model_type': best_name,
            'n_features': len(self.feature_columns),
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'train_end_date': str(train_dates.max().date()) if temporal else None,
            'test_start_date': str(test_dates.min().date()) if temporal else None,
            'test_end_date': str(test_dates.max().date()) if temporal else None,
        }
        metrics.update(self._probability_metrics(
            y_train, y_test, self.model.predict_proba(X_test)[:, 1]
        ))

        model_step = self.model.named_steps['model'] if hasattr(self.model, 'named_steps') else self.model
        if hasattr(model_step, 'feature_importances_'):
            metrics['feature_importance'] = dict(zip(
                self.feature_columns,
                [float(x) for x in model_step.feature_importances_]
            ))

        logger.info("✓ Selected model: %s with test accuracy %.3f", best_name, test_score)
        logger.info(
            "📈 Test Brier %.4f (baseline %.4f), log loss %.4f (baseline %.4f), gate %s",
            metrics['test_brier'], metrics['baseline_brier'],
            metrics['test_log_loss'], metrics['baseline_log_loss'],
            'passed' if metrics['passes_probability_gate'] else 'failed',
        )

        return metrics

    @staticmethod
    def _probability_metrics(y_train: pd.Series, y_test: pd.Series, test_probs: np.ndarray,
                             n_bins: int = 10) -> dict:
        """Brier score, log loss, base-rate baselines and calibration bins for the held-out test set."""
        y_true = np.asarray(y_test, dtype=int)
        probs = np.clip(np.asarray(test_probs, dtype=float), 0.0, 1.0)
        base_rate = float(np.mean(np.asarray(y_train, dtype=int)))
        baseline_probs = np.full(len(y_true), base_rate)

        test_brier = float(brier_score_loss(y_true, probs))
        test_log_loss = float(log_loss(y_true, probs, labels=[0, 1]))
        baseline_brier = float(brier_score_loss(y_true, baseline_probs))
        baseline_log_loss = float(log_loss(y_true, baseline_probs, labels=[0, 1]))

        observed_rate, mean_predicted = calibration_curve(y_true, probs, n_bins=n_bins, strategy='uniform')
        # calibration_curve drops empty bins; count the non-empty ones with the same binning.
        bin_ids = np.searchsorted(np.linspace(0.0, 1.0, n_bins + 1)[1:-1], probs)
        bin_counts = np.bincount(bin_ids, minlength=n_bins)

        return {
            'test_brier': test_brier,
            'test_log_loss': test_log_loss,
            'baseline_brier': baseline_brier,
            'baseline_log_loss': baseline_log_loss,
            'train_base_rate': base_rate,
            'passes_probability_gate': bool(
                test_brier < baseline_brier and test_log_loss < baseline_log_loss
            ),
            'calibration': {
                'mean_predicted': [float(x) for x in mean_predicted],
                'observed_rate': [float(x) for x in observed_rate],
                'count': [int(x) for x in bin_counts[bin_counts > 0]],
            },
        }

    @staticmethod
    def _validate_estimator(model) -> None:
        """Raise ValueError unless ``model`` is a fitted, real binary classifier."""
        if model is None or not (hasattr(model, 'predict_proba') and hasattr(model, 'predict')):
            raise ValueError(
                f"Trained model must be an estimator with predict and predict_proba, got {type(model).__name__}"
            )

        final_step = model.steps[-1][1] if hasattr(model, 'steps') else model
        if isinstance(final_step, DummyClassifier):
            raise ValueError("Refusing to use a DummyClassifier as the trained model")

        classes = getattr(model, 'classes_', None)
        if classes is None:
            raise ValueError("Trained model is not fitted (no classes_)")
        try:
            labels = [int(label) for label in classes]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Trained model classes must be 0/1, got {list(classes)}") from exc
        if labels != [0, 1]:
            raise ValueError(f"Trained model classes must be [0, 1], got {list(classes)}")

    def _verify_saved_artifact(self, path: Path, expected_sha256: str) -> None:
        """Reload a written artifact and confirm checksum and predictions match the in-memory model."""
        if self._file_sha256(path) != expected_sha256:
            raise ValueError(f"Checksum mismatch after saving {path}")

        loaded_model = joblib.load(path)
        self._validate_estimator(loaded_model)

        verification_rows = getattr(self, '_verification_rows', None)
        if verification_rows is not None and len(verification_rows) > 0:
            expected = self.model.predict_proba(verification_rows)
            actual = loaded_model.predict_proba(verification_rows)
            if expected.shape != actual.shape or not np.allclose(expected, actual):
                raise ValueError(f"Reloaded model predictions differ from the trained model: {path}")

    @staticmethod
    def _file_sha256(path: Path) -> str:
        """Compute a SHA256 checksum for a file."""
        digest = hashlib.sha256()
        with open(path, 'rb') as file_handle:
            for chunk in iter(lambda: file_handle.read(8192), b''):
                digest.update(chunk)
        return digest.hexdigest()

    def save_model(self, metrics: dict) -> tuple:
        """Save the trained model and metadata."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config = getattr(self, 'config', {}) or {}
        project_root = getattr(self, 'project_root', Path(__file__).resolve().parents[2])
        model_dir = getattr(self, 'model_dir', project_root / 'models')
        feature_columns = getattr(self, 'feature_columns', []) or []

        # Never persist a placeholder or unfitted model.
        self._validate_estimator(self.model)

        # Save model and prove it reloads before writing any metadata
        model_file = model_dir / f"nba_model_{timestamp}.joblib"
        joblib.dump(self.model, model_file)
        model_sha256 = self._file_sha256(model_file)
        try:
            self._verify_saved_artifact(model_file, model_sha256)
        except Exception:
            model_file.unlink(missing_ok=True)
            raise

        # Save metadata
        model_type = self.model.__class__.__name__ if self.model is not None else 'unknown'
        metadata = {
            'created_at': datetime.now().isoformat(),
            'model_file': str(model_file.name),
            'model_type': model_type,
            'model_name': (metrics or {}).get('model_type', model_type),
            'model_sha256': model_sha256,
            'feature_columns': feature_columns,
            'metrics': metrics,
            'config': config
        }

        metadata_file = model_dir / f"nba_model_{timestamp}_metadata.yml"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            yaml.dump(metadata, f, default_flow_style=False)

        # Also save as "latest" for easy loading
        latest_model = model_dir / "nba_model_latest.joblib"
        latest_metadata = model_dir / "nba_model_latest_metadata.yml"

        # Write "latest" to a temporary file and only replace the real one once verified.
        staged_latest = model_dir / "nba_model_latest.joblib.tmp"
        joblib.dump(self.model, staged_latest)
        latest_sha256 = self._file_sha256(staged_latest)
        try:
            self._verify_saved_artifact(staged_latest, latest_sha256)
        except Exception:
            staged_latest.unlink(missing_ok=True)
            raise
        os.replace(staged_latest, latest_model)

        latest_metadata_payload = dict(metadata)
        latest_metadata_payload['model_file'] = str(latest_model.name)
        latest_metadata_payload['model_type'] = model_type
        latest_metadata_payload['model_sha256'] = latest_sha256
        with open(latest_metadata, 'w', encoding='utf-8') as f:
            yaml.dump(latest_metadata_payload, f, default_flow_style=False)

        logger.info("💾 Model saved to: %s", model_file)
        logger.info("📄 Metadata saved to: %s", metadata_file)

        return model_file, metadata_file

    def train_and_save(self, use_temporal_split: bool = True) -> dict:
        """Complete training pipeline."""
        logger.info("%s", "=" * 80)
        logger.info("🏀 NBA MODEL TRAINING PIPELINE")
        logger.info("%s", "=" * 80)

        # Load data
        df = self.load_features()

        # Prepare data
        X, y = self.prepare_training_data(df)

        # Train model with temporal validation
        metrics = self.train_model(X, y, df, use_temporal_split)

        # Save model
        model_file, metadata_file = self.save_model(metrics)

        logger.info("%s", "=" * 80)
        logger.info("✅ MODEL TRAINING COMPLETED")
        logger.info("📊 Test Accuracy: %s", f"{metrics['test_accuracy']:.3f}")
        logger.info("📁 Model File: %s", model_file)
        logger.info("%s", "=" * 80)

        return metrics


def train_model(config: dict = None) -> dict:
    """Convenience function to train the NBA model."""
    trainer = NBAModelTrainer(config)
    return trainer.train_and_save()


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

    parser = argparse.ArgumentParser(description="NBA Model Training")
    parser.add_argument("--config", type=Path, help="Path to config YAML file")
    args = parser.parse_args()

    config = {}
    if args.config and args.config.exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}

    metrics = train_model(config)
    logger.info("\n📋 Final metrics:")
    logger.info("  - Accuracy: %s", f"{metrics['test_accuracy']:.3f}")
    logger.info("  - CV Score: %s ± %s", f"{metrics['cv_mean']:.3f}", f"{metrics['cv_std']:.3f}")
    logger.info("  - Features: %s", metrics['n_features'])
