"""
Keep completed-game history current and settle logged bets.

The live feature builder reads ``data/processed/games_*.csv``. The Kaggle
dataset stops updating, so this module pulls the current season's team game
log from stats.nba.com (``nba_api`` LeagueGameLog), turns it into the same
one-row-per-game schema, and writes ``games_live_<season>.csv``. That name
sorts after the Kaggle files, so its rows win when a game appears in both.

The same results settle unsettled bets in the bet log. Game ids are the NBA
ids used by the live scoreboard, so they match the logged bets.
"""

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import pandas as pd

logger = logging.getLogger(__name__)

SEASON_TYPES = ('Regular Season', 'Playoffs')

# LeagueGameLog column -> games schema suffix (``<name>_home`` / ``<name>_away``)
_STAT_COLUMNS = {
    'TEAM_ID': 'team_id', 'TEAM_ABBREVIATION': 'team_abbreviation', 'TEAM_NAME': 'team_name',
    'MATCHUP': 'matchup', 'WL': 'wl', 'MIN': 'min', 'FGM': 'fgm', 'FGA': 'fga', 'FG_PCT': 'fg_pct',
    'FG3M': 'fg3m', 'FG3A': 'fg3a', 'FG3_PCT': 'fg3_pct', 'FTM': 'ftm', 'FTA': 'fta', 'FT_PCT': 'ft_pct',
    'OREB': 'oreb', 'DREB': 'dreb', 'REB': 'reb', 'AST': 'ast', 'STL': 'stl', 'BLK': 'blk',
    'TOV': 'tov', 'PF': 'pf', 'PTS': 'pts', 'PLUS_MINUS': 'plus_minus',
}


def season_for(day: date) -> str:
    """NBA season string ("2025-26") that ``day`` falls in; seasons roll over in August."""
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def fetch_team_game_log(season: str, date_to: date, season_type: str) -> pd.DataFrame:
    """One row per team per completed game, from stats.nba.com."""
    from nba_api.stats.endpoints import leaguegamelog

    log = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation='T',
        date_to_nullable=date_to.strftime('%m/%d/%Y'),
        timeout=60,
    )
    return log.get_data_frames()[0]


def team_log_to_games(log: pd.DataFrame) -> pd.DataFrame:
    """Pair the two team rows of each game into one row with ``_home``/``_away`` columns.

    The home team's MATCHUP reads "BOS vs. NYK"; the away team's "NYK @ BOS".
    Games without exactly one home and one away row (not yet complete) are dropped.
    """
    columns = ['game_id', 'game_date', 'season_id', 'home_win', 'away_win']
    if log is None or log.empty:
        return pd.DataFrame(columns=columns)

    log = log.copy()
    log['GAME_ID'] = log['GAME_ID'].astype(str)
    log['is_home'] = log['MATCHUP'].str.contains(' vs. ', regex=False)
    complete = log.groupby('GAME_ID')['is_home'].agg(['sum', 'count'])
    complete = complete[(complete['sum'] == 1) & (complete['count'] == 2)].index
    log = log[log['GAME_ID'].isin(complete) & log['WL'].isin(['W', 'L'])]

    stats = [c for c in _STAT_COLUMNS if c in log.columns]
    sides = {}
    for side, is_home in (('home', True), ('away', False)):
        rows = log[log['is_home'] == is_home].set_index('GAME_ID')
        sides[side] = rows[stats].rename(columns={c: f"{_STAT_COLUMNS[c]}_{side}" for c in stats})

    games = sides['home'].join(sides['away'], how='inner')
    home_rows = log[log['is_home']].set_index('GAME_ID').loc[games.index]
    games.insert(0, 'season_id', pd.to_numeric(home_rows['SEASON_ID']).astype(int))
    games.insert(0, 'game_date', pd.to_datetime(home_rows['GAME_DATE']).dt.date)
    games = games.reset_index().rename(columns={'GAME_ID': 'game_id'})
    games['home_win'] = games['wl_home'] == 'W'
    games['away_win'] = games['wl_away'] == 'W'
    return games.sort_values(['game_date', 'game_id']).reset_index(drop=True)


def winners(games: pd.DataFrame) -> pd.DataFrame:
    """``game_id`` and ``winner`` (team abbreviation) for settling bets."""
    if games.empty:
        return pd.DataFrame(columns=['game_id', 'winner'])
    winner = games['team_abbreviation_home'].where(games['home_win'], games['team_abbreviation_away'])
    return pd.DataFrame({'game_id': games['game_id'].astype(str), 'winner': winner})


def update_game_history(processed_dir: Path, through: date,
                        fetch: Callable[[str, date, str], pd.DataFrame] = fetch_team_game_log,
                        season_types: Iterable[str] = SEASON_TYPES) -> Dict:
    """Write completed games of ``through``'s season, up to and including ``through``.

    Returns ``games`` (the season's completed games), ``new_games`` (not in the
    file before), ``last_game_date`` and ``path``. Raises if the fetch fails, so a
    failed update is never mistaken for a day with no games.
    """
    season = season_for(through)
    frames = [team_log_to_games(fetch(season, through, season_type)) for season_type in season_types]
    games = pd.concat([f for f in frames if not f.empty] or frames[:1], ignore_index=True)
    games = games[pd.to_datetime(games['game_date']).dt.date <= through] if not games.empty else games

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / f"games_live_{season.replace('-', '_')}.csv"

    known = set()
    if path.exists():
        existing = pd.read_csv(path, dtype={'game_id': str})
        known = set(existing['game_id'])
        games = (pd.concat([existing, games], ignore_index=True)
                 .drop_duplicates(subset='game_id', keep='last'))
        games['game_date'] = pd.to_datetime(games['game_date']).dt.date
        games = games.sort_values(['game_date', 'game_id']).reset_index(drop=True)

    if not games.empty:
        tmp = path.with_suffix('.csv.tmp')
        games.to_csv(tmp, index=False)
        tmp.replace(path)

    new_games = int((~games['game_id'].isin(known)).sum()) if not games.empty else 0
    last = games['game_date'].max() if not games.empty else None
    logger.info("Game history %s: %s games (%s new) through %s", season, len(games), new_games, last)
    return {'games': games, 'new_games': new_games, 'last_game_date': last, 'path': path}


def update_results_and_settle(processed_dir: Path, target_date: date,
                              fetch: Callable[[str, date, str], pd.DataFrame] = fetch_team_game_log,
                              db_path: Optional[Path] = None) -> Dict:
    """Add games completed before ``target_date`` to history, then settle logged bets."""
    try:
        from tracking.bet_log import settle_results
    except ImportError:  # imported as src.ingest...
        from src.tracking.bet_log import settle_results

    update = update_game_history(processed_dir, target_date - timedelta(days=1), fetch=fetch)
    settled = settle_results(winners(update['games']), db_path=db_path)
    return {
        'new_games': update['new_games'],
        'last_game_date': update['last_game_date'],
        'bets_settled': settled,
    }
