"""
Keep completed-game history current and settle logged bets.

The live feature builder reads ``data/processed/games_*.csv``. The Kaggle
dataset stops updating, so this module reads final scores from ESPN's public
NBA scoreboard (one request per day), turns completed games into the same
one-row-per-game schema, and writes ``games_live_<season>.csv``. That name
sorts after the Kaggle files, so its rows win when a game appears in both.

nba.com is not used: stats.nba.com hangs and cdn.nba.com answers 403 to
scripts. The model's features only need scores, results and dates, which the
scoreboard has, so box-score columns are written empty. Team codes are
converted to NBA codes (ESPN's GS, NY, WSH become GSW, NYK, WAS) to match the
training data.

The same results settle unsettled bets in the bet log, matched by game id or,
when the bet was logged under another source's id, by date and teams.
"""

import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from .realtime_odds_integration import _team_code
except ImportError:  # run as a standalone script
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from realtime_odds_integration import _team_code

logger = logging.getLogger(__name__)

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
# ESPN season type -> Kaggle season_id prefix: 2 regular season, 3 -> 4 playoffs,
# 5 play-in. Preseason and All-Star (not NBA teams) are left out, as in training.
SEASON_TYPE_PREFIX = {2: 2, 3: 4, 5: 5}
NBA_TEAMS = frozenset({
    'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW', 'HOU', 'IND', 'LAC',
    'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK', 'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC',
    'SAS', 'TOR', 'UTA', 'WAS',
})
BOX_SCORE_COLUMNS = ('fg_pct', 'fg3_pct', 'ft_pct', 'reb', 'ast', 'stl', 'blk', 'tov')
# Days re-read before the last stored game, in case a late game was not final yet.
OVERLAP_DAYS = 2


def season_for(day: date) -> str:
    """NBA season string ("2025-26") that ``day`` falls in; seasons roll over in August."""
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def season_start(day: date) -> date:
    """First day to read for ``day``'s season (preseason games are filtered out)."""
    return date(int(season_for(day)[:4]), 10, 1)


def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=('GET',))
    session.mount('https://', HTTPAdapter(max_retries=retry))
    session.headers.update({'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    return session


def fetch_scoreboard(day: date, session: Optional[requests.Session] = None, timeout: float = 30) -> dict:
    """ESPN's NBA scoreboard for one US Eastern calendar day."""
    session = session or _session()
    response = session.get(SCOREBOARD_URL, params={'dates': day.strftime('%Y%m%d'), 'limit': 100},
                           timeout=timeout)
    response.raise_for_status()
    board = response.json()
    if 'events' not in board:
        raise ValueError(f"ESPN scoreboard for {day} has no events list")
    return board


def scoreboard_to_games(board: dict, day: date) -> pd.DataFrame:
    """Completed NBA games on ``day``'s scoreboard, one row each, in the games-file schema."""
    rows = []
    for event in board.get('events', []):
        season = event.get('season') or {}
        prefix = SEASON_TYPE_PREFIX.get(season.get('type'))
        status = (event.get('status') or {}).get('type') or {}
        competition = (event.get('competitions') or [{}])[0]
        if prefix is None or not status.get('completed') or not season.get('year'):
            continue

        sides = {}
        for competitor in competition.get('competitors', []):
            team = competitor.get('team') or {}
            sides[competitor.get('homeAway')] = {
                'team_id': team.get('id'),
                'team_abbreviation': _team_code(team.get('abbreviation', '')),
                'team_name': team.get('displayName'),
                'pts': competitor.get('score'),
            }
        home, away = sides.get('home'), sides.get('away')
        if not home or not away or not {home['team_abbreviation'], away['team_abbreviation']} <= NBA_TEAMS:
            continue
        try:
            pts_home, pts_away = int(float(home['pts'])), int(float(away['pts']))
        except (TypeError, ValueError):
            logger.warning("Scoreboard: skipping final game %s without scores", event.get('id'))
            continue
        if pts_home == pts_away:
            continue

        # ESPN's season year is the year the season ends (2027 for 2026-27);
        # Kaggle's season_id uses the year it starts (22026).
        row = {'game_id': str(event.get('id')), 'game_date': day,
               'season_id': prefix * 10000 + int(season['year']) - 1}
        for side, team, pts in (('home', home, pts_home), ('away', away, pts_away)):
            row[f'team_id_{side}'] = team['team_id']
            row[f'team_abbreviation_{side}'] = team['team_abbreviation']
            row[f'team_name_{side}'] = team['team_name']
            row[f'pts_{side}'] = pts
            for column in BOX_SCORE_COLUMNS:
                row[f'{column}_{side}'] = None
        row['home_win'] = pts_home > pts_away
        row['away_win'] = pts_away > pts_home
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=['game_id', 'game_date', 'season_id', 'home_win', 'away_win'])
    return pd.DataFrame(rows).sort_values('game_id').reset_index(drop=True)


def winners(games: pd.DataFrame) -> pd.DataFrame:
    """Game id, date, teams and ``winner`` (NBA team code) for settling bets."""
    columns = ['game_id', 'game_date', 'home_team', 'away_team', 'winner']
    if games.empty:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame({
        'game_id': games['game_id'].astype(str),
        'game_date': games['game_date'],
        'home_team': games['team_abbreviation_home'],
        'away_team': games['team_abbreviation_away'],
        'winner': games['team_abbreviation_home'].where(games['home_win'], games['team_abbreviation_away']),
    })[columns]


def update_game_history(processed_dir: Path, through: date,
                        fetch: Callable[[date], dict] = None, pause: float = 0.2) -> Dict:
    """Store completed games of ``through``'s season, up to and including ``through``.

    The first run reads every day since the season started; later runs read only
    the days after the last stored game (re-reading the last ``OVERLAP_DAYS``).
    Returns ``games`` (the season's stored games), ``new_games``,
    ``last_game_date``, ``days_read`` and ``path``. Raises if any day fails to
    load, so a failed update is never mistaken for a day with no games; days
    already read are not saved in that case and are read again next time.
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    season = season_for(through)
    path = processed_dir / f"games_live_{season.replace('-', '_')}.csv"

    existing = pd.DataFrame()
    first_day = season_start(through)
    if path.exists():
        existing = pd.read_csv(path, dtype={'game_id': str})
        existing['game_date'] = pd.to_datetime(existing['game_date']).dt.date
        if not existing.empty:
            first_day = max(first_day, existing['game_date'].max() - timedelta(days=OVERLAP_DAYS))

    if fetch is None:
        session = _session()
        fetch = lambda day: fetch_scoreboard(day, session=session)  # noqa: E731

    frames, days_read, day = [], 0, first_day
    while day <= through:
        frames.append(scoreboard_to_games(fetch(day), day))
        days_read += 1
        day += timedelta(days=1)
        if pause and day <= through:
            time.sleep(pause)

    fetched = [f for f in frames if not f.empty]
    games = pd.concat([existing, *fetched], ignore_index=True) if fetched or not existing.empty else pd.DataFrame()
    known = set(existing['game_id']) if not existing.empty else set()
    if not games.empty:
        games = games.drop_duplicates(subset='game_id', keep='last')
        games = games.sort_values(['game_date', 'game_id']).reset_index(drop=True)

    if not games.empty:
        tmp = path.with_suffix('.csv.tmp')
        games.to_csv(tmp, index=False)
        tmp.replace(path)

    new_games = int((~games['game_id'].isin(known)).sum()) if not games.empty else 0
    last = games['game_date'].max() if not games.empty else None
    logger.info("Game history %s: %s games (%s new) through %s, %s day(s) read",
                season, len(games), new_games, last, days_read)
    return {'games': games, 'new_games': new_games, 'last_game_date': last,
            'days_read': days_read, 'path': path}


def update_results_and_settle(processed_dir: Path, target_date: date,
                              fetch: Callable[[date], dict] = None,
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


def backfill_seasons(processed_dir: Path, first_season: int, through: Optional[date] = None,
                     fetch: Callable[[date], dict] = None, pause: float = 0.2) -> Dict[str, Dict]:
    """Store every season from ``first_season`` (its start year, e.g. 2023 for
    2023-24) up to the one containing ``through`` (default: yesterday).

    Each season reads October 1 to June 30, one request per day (a full season
    takes a few minutes); seasons already stored only re-read their last days.
    Returns each season's update, keyed by season string.
    """
    through = through or date.today() - timedelta(days=1)
    last_season = int(season_for(through)[:4])
    if first_season > last_season:
        raise ValueError(f"first_season {first_season} is after the current season {last_season}")

    updates = {}
    for start_year in range(first_season, last_season + 1):
        season_end = min(date(start_year + 1, 6, 30), through)
        logger.info("Backfilling %s through %s", season_for(season_end), season_end)
        updates[season_for(season_end)] = update_game_history(processed_dir, season_end, fetch=fetch, pause=pause)
    return updates


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
    parser = argparse.ArgumentParser(description="Store completed NBA games from ESPN in data/processed")
    parser.add_argument("--from-season", type=int, required=True,
                        help="First season's start year, e.g. 2023 for 2023-24")
    parser.add_argument("--processed-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent / "data" / "processed")
    args = parser.parse_args()

    for season, update in backfill_seasons(args.processed_dir, args.from_season).items():
        logger.info("%s: %s games (%s new) through %s -> %s", season, len(update['games']),
                    update['new_games'], update['last_game_date'], update['path'].name)
