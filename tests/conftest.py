"""Shared test setup."""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parent.parent / "src"))


@pytest.fixture(autouse=True)
def _no_local_game_history(monkeypatch):
    """Keep tests independent of whatever data/processed holds on this machine.

    Predictors would otherwise load the local game history for live team
    features. Tests that need history set ``predictor._history_cache`` themselves.
    """
    import predict.predict_games as predict_games

    monkeypatch.setattr(predict_games, 'load_default_game_history', lambda: None)
