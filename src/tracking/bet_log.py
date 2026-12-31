"""
Bet log: record every recommended bet, settle it, and report results.

Each recommendation is stored with the model version, the model's win
probability, the odds taken (with bookmaker and quote time), and the stake.
Settling fills in the result, profit and closing odds. The report gives ROI,
closing-line value (CLV), Brier score and calibration per time period, which
shows whether the model adds value beyond a noisy short-term win rate.

Storage is a SQLite file (default ``data/performance.db``) in its own
``bet_log`` table.
"""

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from ingest.realtime_odds_integration import _team_code
except ImportError:
    def _team_code(team) -> str:
        return str(team).strip().upper()

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "performance.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bet_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    game_date TEXT,
    home_team TEXT,
    away_team TEXT,
    team TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_prob REAL NOT NULL,
    odds_taken REAL NOT NULL,
    odds_bookmaker TEXT,
    odds_timestamp TEXT,
    stake REAL NOT NULL,
    expected_value REAL,
    recorded_at TEXT NOT NULL,
    won INTEGER,
    profit REAL,
    closing_odds REAL,
    settled_at TEXT,
    closing_odds_at TEXT,
    UNIQUE (game_id, team, model_version)
)
"""


@contextmanager
def _connect(db_path: Optional[Path]):
    """Open the log database, create the table if needed, commit on success and always close."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute(_SCHEMA)
        # Logs created before closing-odds snapshots existed lack this column.
        columns = {row[1] for row in connection.execute("PRAGMA table_info(bet_log)")}
        if 'closing_odds_at' not in columns:
            connection.execute("ALTER TABLE bet_log ADD COLUMN closing_odds_at TEXT")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _iso(value) -> Optional[str]:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(timestamp) else timestamp.isoformat()


def _date(value) -> Optional[str]:
    timestamp = pd.to_datetime(value, errors='coerce')
    return None if pd.isna(timestamp) else timestamp.date().isoformat()


def model_version(model_metadata: Optional[Dict]) -> str:
    """Identify the model that made a prediction: checksum prefix plus creation time."""
    metadata = model_metadata or {}
    sha = str(metadata.get('model_sha256') or 'unknown')[:12]
    created_at = metadata.get('created_at') or 'unknown'
    return f"{sha}@{created_at}"


def record_recommendations(bets_df: pd.DataFrame, model_metadata: Optional[Dict],
                           db_path: Optional[Path] = None) -> int:
    """Store each recommended bet. Returns how many new rows were written.

    Re-recording the same game, team and model version is ignored, so rerunning
    the daily pipeline does not create duplicates.
    """
    if bets_df is None or bets_df.empty or 'recommended_bet' not in bets_df.columns:
        return 0

    recommended = bets_df[bets_df['recommended_bet'].fillna(False).astype(bool)]
    recommended = recommended[pd.to_numeric(recommended['stake_amount'], errors='coerce') > 0]
    if recommended.empty:
        return 0

    version = model_version(model_metadata)
    recorded_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            str(bet['game_id']),
            _date(bet.get('game_date')),
            bet.get('home_team'),
            bet.get('away_team'),
            str(bet['best_bet_team']),
            version,
            # The model's own probability (not the market blend that was bet), so
            # Brier score and calibration judge the model.
            float(bet['best_bet_model_prob'] if pd.notna(bet.get('best_bet_model_prob')) else bet['best_bet_prob']),
            float(bet['best_bet_odds']),
            bet.get('odds_bookmaker'),
            _iso(bet.get('odds_timestamp')),
            float(bet['stake_amount']),
            float(bet.get('expected_value', np.nan)),
            recorded_at,
        )
        for _, bet in recommended.iterrows()
    ]

    with _connect(db_path) as connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO bet_log (
                game_id, game_date, home_team, away_team, team, model_version,
                model_prob, odds_taken, odds_bookmaker, odds_timestamp, stake,
                expected_value, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        written = connection.total_changes - before

    logger.info("Bet log: recorded %s new bet(s) for model %s", written, version)
    return written


def _open_bets_for(connection, game) -> list:
    """Unsettled bets on ``game``: by game id, else by date and (normalized) teams.

    Rows are (id, team, home_team, away_team, odds_taken, stake).
    """
    columns = "SELECT id, team, home_team, away_team, odds_taken, stake FROM bet_log "
    bets = connection.execute(columns + "WHERE game_id = ? AND won IS NULL", (str(game['game_id']),)).fetchall()
    if not bets and all(pd.notna(game.get(c)) for c in ('game_date', 'home_team', 'away_team')):
        same_day = connection.execute(
            columns + "WHERE substr(game_date, 1, 10) = ? AND won IS NULL", (str(game['game_date'])[:10],)
        ).fetchall()
        matchup = (_team_code(game['home_team']), _team_code(game['away_team']))
        bets = [bet for bet in same_day if (_team_code(bet[2]), _team_code(bet[3])) == matchup]
    return bets


def record_closing_odds(lines_df: pd.DataFrame, db_path: Optional[Path] = None, now=None) -> int:
    """Save pre-game prices as each unsettled bet's closing odds. Returns bets updated.

    ``lines_df`` has ``game_id``, ``game_date``, ``home_team``, ``away_team`` and
    decimal ``home_odds`` / ``away_odds`` for games that have not started. Each
    call overwrites the last, so the latest snapshot before tip-off is the close;
    ``closing_odds_at`` says when it was taken.
    """
    if lines_df is None or lines_df.empty:
        return 0
    taken_at = (now or datetime.now(timezone.utc)).isoformat()
    updated = 0
    with _connect(db_path) as connection:
        for _, line in lines_df.iterrows():
            for bet_id, team, home_team, *_ in _open_bets_for(connection, line):
                side = 'home_odds' if _team_code(team) == _team_code(home_team) else 'away_odds'
                price = pd.to_numeric(line.get(side), errors='coerce')
                if pd.isna(price) or price <= 1:
                    continue
                connection.execute("UPDATE bet_log SET closing_odds = ?, closing_odds_at = ? WHERE id = ?",
                                   (float(price), taken_at, bet_id))
                updated += 1
    logger.info("Bet log: closing odds saved for %s bet(s)", updated)
    return updated


def settle_results(results_df: pd.DataFrame, db_path: Optional[Path] = None) -> int:
    """Fill in outcome, profit and closing odds for unsettled bets. Returns rows settled.

    ``results_df`` needs ``game_id`` and ``winner`` (the winning team's code).
    With ``game_date``, ``home_team`` and ``away_team`` too, bets logged under
    another source's game id (e.g. an ESPN id against NBA results) are matched
    by date and teams. Team codes are compared after normalizing aliases
    (GS = GSW). Optional ``home_closing_odds`` / ``away_closing_odds`` give the closing
    decimal price for each side, used for closing-line value. Bets already
    settled, or for games not in ``results_df``, are left untouched.
    """
    if results_df is None or results_df.empty:
        return 0

    settled_at = datetime.now(timezone.utc).isoformat()
    settled = 0
    with _connect(db_path) as connection:
        for _, result in results_df.iterrows():
            game_id = str(result['game_id'])
            winner = result.get('winner')
            if winner is None or pd.isna(winner):
                continue

            winner = _team_code(winner)
            bets = _open_bets_for(connection, result)
            for bet_id, team, home_team, away_team, odds_taken, stake in bets:
                team, home_team, away_team = _team_code(team), _team_code(home_team), _team_code(away_team)
                if winner not in (home_team, away_team) and winner != team:
                    logger.warning("Bet log: winner %r is not a team in game %s; not settled", winner, game_id)
                    continue
                won = int(winner == team)
                profit = stake * (odds_taken - 1) if won else -stake

                closing_column = 'home_closing_odds' if team == home_team else 'away_closing_odds'
                closing_odds = pd.to_numeric(result.get(closing_column), errors='coerce')
                closing_odds = float(closing_odds) if pd.notna(closing_odds) and closing_odds > 1 else None

                # Keep a closing price saved before tip-off when results carry none.
                connection.execute(
                    "UPDATE bet_log SET won = ?, profit = ?, closing_odds = COALESCE(?, closing_odds), "
                    "settled_at = ? WHERE id = ?",
                    (won, float(profit), closing_odds, settled_at, bet_id),
                )
                settled += 1

    logger.info("Bet log: settled %s bet(s)", settled)
    return settled


def load_bet_log(db_path: Optional[Path] = None) -> pd.DataFrame:
    with _connect(db_path) as connection:
        return pd.read_sql_query("SELECT * FROM bet_log ORDER BY game_date, id", connection)


def performance_report(db_path: Optional[Path] = None, period: str = 'M',
                       n_bins: int = 10) -> Dict[str, pd.DataFrame]:
    """Summarize settled bets per period (pandas period code, e.g. 'M', 'W').

    Returns ``{'summary': ..., 'calibration': ...}``:

    - summary: bets, unsettled bets, stake, profit, ROI, win rate, mean model
      probability, mean CLV (``odds_taken / closing_odds - 1``) and Brier score.
      Only settled bets count towards ROI.
    - calibration: per period and probability bin, the mean predicted
      probability against the actual win rate.
    """
    log = load_bet_log(db_path)
    summary_columns = [
        'period', 'bets', 'unsettled_bets', 'stake', 'profit', 'roi', 'win_rate',
        'mean_model_prob', 'mean_clv', 'clv_bets', 'brier',
    ]
    calibration_columns = ['period', 'bin', 'mean_predicted', 'observed_win_rate', 'bets']
    if log.empty:
        return {'summary': pd.DataFrame(columns=summary_columns),
                'calibration': pd.DataFrame(columns=calibration_columns)}

    log['period'] = pd.to_datetime(log['game_date'], errors='coerce').dt.to_period(period).astype(str)
    log['clv'] = log['odds_taken'] / log['closing_odds'] - 1

    summary_rows = []
    calibration_rows = []
    for period_label, group in log.groupby('period', sort=True):
        settled = group[group['won'].notna()]
        stake = float(settled['stake'].sum())
        profit = float(settled['profit'].sum())
        won = settled['won'].astype(float)
        clv = settled['clv'].dropna()
        summary_rows.append({
            'period': period_label,
            'bets': int(len(settled)),
            'unsettled_bets': int(len(group) - len(settled)),
            'stake': stake,
            'profit': profit,
            'roi': profit / stake if stake > 0 else np.nan,
            'win_rate': float(won.mean()) if len(settled) else np.nan,
            'mean_model_prob': float(settled['model_prob'].mean()) if len(settled) else np.nan,
            'mean_clv': float(clv.mean()) if len(clv) else np.nan,
            'clv_bets': int(len(clv)),
            'brier': float(((settled['model_prob'] - won) ** 2).mean()) if len(settled) else np.nan,
        })

        if len(settled):
            # Integer binning (with a tiny tolerance) so 0.60 lands in 0.6-0.7, not 0.5-0.6.
            bin_ids = np.clip(np.floor(settled['model_prob'].to_numpy() * n_bins + 1e-9), 0, n_bins - 1).astype(int)
            for bin_id in sorted(set(bin_ids)):
                in_bin = settled[bin_ids == bin_id]
                calibration_rows.append({
                    'period': period_label,
                    'bin': f"{bin_id / n_bins:.1f}-{(bin_id + 1) / n_bins:.1f}",
                    'mean_predicted': float(in_bin['model_prob'].mean()),
                    'observed_win_rate': float(in_bin['won'].astype(float).mean()),
                    'bets': int(len(in_bin)),
                })

    return {
        'summary': pd.DataFrame(summary_rows, columns=summary_columns),
        'calibration': pd.DataFrame(calibration_rows, columns=calibration_columns),
    }
