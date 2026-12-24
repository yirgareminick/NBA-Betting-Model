"""
Keep completed-game history current and settle logged bets.

The live feature builder reads ``data/processed/games_*.csv``. The Kaggle
dataset stops updating, so this module reads the season schedule from the
nba.com CDN (one request, final scores included), turns completed games into
the same one-row-per-game schema, and writes ``games_live_<season>.csv``. That
name sorts after the Kaggle files, so its rows win when a game appears in both.

stats.nba.com is not used: it often never answers requests from home networks.
The model's features only need scores, results and dates, which the schedule
has. Box-score columns are written empty.

The same results settle unsettled bets in the bet log. Game ids are the NBA
ids used by the live scoreboard, so they match the logged bets.
"""

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
FINAL = 3
# Game id "0022500101": third digit is the game type (Kaggle's season_id prefix).
# 2 regular season, 4 playoffs, 5 play-in. Preseason, All-Star and the NBA Cup
# final (not a regular-season game) are left out, as in the training data.
GAME_TYPES = {'2', '4', '5'}
BOX_SCORE_COLUMNS = ('fg_pct', 'fg3_pct', 'ft_pct', 'reb', 'ast', 'stl', 'blk', 'tov')


def season_for(day: date) -> str:
    """NBA season string ("2025-26") that ``day`` falls in; seasons roll over in August."""
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def fetch_schedule(timeout: float = 30) -> dict:
    """The current season's schedule from the nba.com CDN, retrying transient failures."""
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=('GET',))
    session.mount('https://', HTTPAdapter(max_retries=retry))
    response = session.get(SCHEDULE_URL, timeout=timeout, headers={
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': 'application/json',
        'Referer': 'https://www.nba.com/',
    })
    response.raise_for_status()
    return response.json()


def _game_date(game: dict, day: dict) -> Optional[date]:
    """Eastern calendar date of the game (how the NBA and the training data date games)."""
    for value, fmt in ((game.get('gameDateEst'), '%Y-%m-%d'), (day.get('gameDate'), '%m/%d/%Y')):
        if value:
            try:
                return datetime.strptime(str(value)[:10], fmt).date()
            except ValueError:
                continue
    return None


def _team(team: dict) -> Dict:
    city, name = (team.get('teamCity') or '').strip(), (team.get('teamName') or '').strip()
    return {
        'team_id': team.get('teamId'),
        'team_abbreviation': team.get('teamTricode'),
        'team_name': f"{city} {name}".strip(),
        'pts': team.get('score'),
    }


def schedule_to_games(schedule: dict) -> pd.DataFrame:
    """Completed games from the CDN schedule, one row each, in the games-file schema."""
    rows = []
    for day in schedule.get('leagueSchedule', {}).get('gameDates', []):
        for game in day.get('games', []):
            game_id = str(game.get('gameId', ''))
            if game.get('gameStatus') != FINAL or len(game_id) != 10 or game_id[2] not in GAME_TYPES:
                continue
            game_date = _game_date(game, day)
            home, away = _team(game.get('homeTeam') or {}), _team(game.get('awayTeam') or {})
            if game_date is None or not home['team_abbreviation'] or not away['team_abbreviation']:
                logger.warning("Schedule: skipping game %s with missing date or teams", game_id)
                continue
            try:
                pts_home, pts_away = int(home['pts']), int(away['pts'])
            except (TypeError, ValueError):
                logger.warning("Schedule: skipping final game %s without scores", game_id)
                continue
            if pts_home == pts_away:
                continue
            row = {
                'game_id': game_id,
                'game_date': game_date,
                'season_id': int(game_id[2]) * 10000 + 2000 + int(game_id[3:5]),
            }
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
    return pd.DataFrame(rows).sort_values(['game_date', 'game_id']).reset_index(drop=True)


def winners(games: pd.DataFrame) -> pd.DataFrame:
    """``game_id`` and ``winner`` (team abbreviation) for settling bets."""
    if games.empty:
        return pd.DataFrame(columns=['game_id', 'winner'])
    winner = games['team_abbreviation_home'].where(games['home_win'], games['team_abbreviation_away'])
    return pd.DataFrame({'game_id': games['game_id'].astype(str), 'winner': winner})


def update_game_history(processed_dir: Path, through: date,
                        fetch: Callable[[], dict] = fetch_schedule) -> Dict:
    """Write completed games of ``through``'s season, up to and including ``through``.

    Returns ``games`` (the season's completed games), ``new_games`` (not in the
    file before), ``last_game_date`` and ``path``. Raises if the fetch fails, so a
    failed update is never mistaken for a day with no games.
    """
    schedule = fetch()
    season = schedule.get('leagueSchedule', {}).get('seasonYear') or season_for(through)
    games = schedule_to_games(schedule)
    if not games.empty:
        games = games[pd.to_datetime(games['game_date']).dt.date <= through]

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
                              fetch: Callable[[], dict] = fetch_schedule,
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
