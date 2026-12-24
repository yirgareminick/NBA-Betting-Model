#!/usr/bin/env python3
"""
Real-Time Odds Integration for NBA Predictions

This script integrates current betting odds with live game data for real-time predictions.
It combines free NBA schedule data with your existing paid odds API.
"""

import logging
import os
from datetime import datetime, date
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import requests
import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv is a project dependency
    load_dotenv = None

logger = logging.getLogger(__name__)

DEFAULT_BOOKMAKERS = ('draftkings', 'fanduel')
ODDS_COLUMNS = [
    'odds_event_id', 'commence_time', 'home_team', 'away_team',
    'home_odds', 'away_odds', 'odds_bookmaker', 'odds_timestamp',
]

# Schedule sources use a few non-standard codes; map them to NBA tricodes.
TEAM_CODE_ALIASES = {
    'GS': 'GSW', 'NO': 'NOP', 'SA': 'SAS', 'NY': 'NYK', 'UTAH': 'UTA',
    'WSH': 'WAS', 'PHO': 'PHX', 'BRK': 'BKN', 'CHO': 'CHA',
}


def _team_code(team) -> str:
    code = str(team).strip().upper()
    return TEAM_CODE_ALIASES.get(code, code)


def _empty_odds_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=ODDS_COLUMNS)


def _load_odds_config() -> dict:
    config_file = Path(__file__).resolve().parents[2] / "configs" / "model.yml"
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            return (yaml.safe_load(f) or {}).get('odds', {}) or {}
    except (OSError, yaml.YAMLError):
        return {}


def attach_odds_to_games(games_df: pd.DataFrame, odds_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Attach one bookmaker's moneyline odds and quote time to each scheduled game.

    Games are matched on home team, away team and US/Eastern game date. Unmatched
    games keep missing odds and no timestamp, so they are never bet.
    """
    result = games_df.copy()
    result['home_odds'] = np.nan
    result['away_odds'] = np.nan
    result['odds_timestamp'] = pd.Series(pd.NaT, index=result.index, dtype='datetime64[ns, UTC]')
    result['odds_bookmaker'] = pd.Series([None] * len(result), index=result.index, dtype=object)
    # Scheduled start: once a game starts, the API quotes live in-game odds, which
    # the pre-game model must never be compared against.
    result['commence_time'] = pd.Series(pd.NaT, index=result.index, dtype='datetime64[ns, UTC]')

    if result.empty or odds_df is None or odds_df.empty:
        return result

    odds = odds_df.copy()
    odds['_home'] = odds['home_team'].map(_team_code)
    odds['_away'] = odds['away_team'].map(_team_code)
    commence = pd.to_datetime(odds['commence_time'], utc=True, errors='coerce')
    odds['_et_date'] = commence.dt.tz_convert('America/New_York').dt.date

    matched = 0
    for idx, game in result.iterrows():
        game_date = pd.to_datetime(game.get('game_date'), errors='coerce')
        if pd.isna(game_date):
            continue
        candidates = odds[
            (odds['_home'] == _team_code(game.get('home_team')))
            & (odds['_away'] == _team_code(game.get('away_team')))
            & (odds['_et_date'] == game_date.date())
        ]
        if candidates.empty:
            continue

        quote = candidates.iloc[0]
        result.at[idx, 'home_odds'] = float(quote['home_odds'])
        result.at[idx, 'away_odds'] = float(quote['away_odds'])
        result.at[idx, 'odds_timestamp'] = pd.to_datetime(quote['odds_timestamp'], utc=True, errors='coerce')
        result.at[idx, 'odds_bookmaker'] = quote['odds_bookmaker']
        result.at[idx, 'commence_time'] = pd.to_datetime(quote['commence_time'], utc=True, errors='coerce')
        matched += 1

    if matched < len(result):
        logger.warning("Odds API: no current odds for %s of %s game(s)", len(result) - matched, len(result))
    return result


class RealTimeOddsIntegrator:
    """Integrates real-time odds with live game schedule."""

    def __init__(self, odds_api_key: str = None, bookmakers: Optional[Iterable[str]] = None,
                 regions: Optional[str] = None):
        """Initialize the real-time odds integration client.

        Args:
            odds_api_key: The Odds API key. Defaults to ``ODDS_API_KEY`` from the
                environment or a local ``.env`` file.
            bookmakers: Bookmaker keys in order of preference. Defaults to
                ``odds.bookmakers`` in configs/model.yml.
            regions: Odds API regions. Defaults to ``odds.regions`` (``us``).
        """
        if load_dotenv is not None:
            load_dotenv()
        config = _load_odds_config()
        self.odds_api_key = odds_api_key or os.getenv('ODDS_API_KEY')
        self.base_url = "https://api.the-odds-api.com/v4"
        self.bookmakers = [b for b in (bookmakers or config.get('bookmakers') or DEFAULT_BOOKMAKERS) if b]
        self.regions = regions or config.get('regions', 'us')

    def get_current_nba_odds(self) -> pd.DataFrame:
        """Get current NBA moneyline odds from The Odds API.

        Returns one row per game with decimal odds from the first preferred
        bookmaker that quotes both sides, and that bookmaker's own
        ``last_update`` time as ``odds_timestamp``. Returns an empty frame when
        there is no key or the request fails. Errors are logged without the
        request URL, which contains the API key.
        """
        if not self.odds_api_key:
            logger.warning("No ODDS_API_KEY set; real odds are unavailable")
            return _empty_odds_frame()

        params = {
            'apiKey': self.odds_api_key,
            'regions': self.regions,
            'markets': 'h2h',  # head-to-head (moneyline)
            'oddsFormat': 'decimal',
            'dateFormat': 'iso',
            'bookmakers': ','.join(self.bookmakers),
        }
        try:
            response = requests.get(f"{self.base_url}/sports/basketball_nba/odds", params=params, timeout=30)
        except requests.RequestException as exc:
            logger.error("Odds API request failed: %s", type(exc).__name__)
            return _empty_odds_frame()

        if response.status_code != 200:
            logger.error("Odds API returned HTTP %s", response.status_code)
            return _empty_odds_frame()

        remaining = response.headers.get('x-requests-remaining')
        if remaining is not None:
            logger.info("Odds API requests remaining this month: %s", remaining)

        try:
            data = response.json()
        except ValueError:
            logger.error("Odds API returned invalid JSON")
            return _empty_odds_frame()

        return self.parse_odds_response(data)

    def parse_odds_response(self, data) -> pd.DataFrame:
        """Turn an Odds API ``/odds`` response into one quote per game."""
        if not isinstance(data, list):
            logger.error("Unexpected Odds API response format: %s", type(data).__name__)
            return _empty_odds_frame()

        records = []
        for game in data:
            if not isinstance(game, dict) or not game.get('home_team') or not game.get('away_team'):
                continue
            home, away = game['home_team'], game['away_team']
            books = {b.get('key'): b for b in game.get('bookmakers', []) if isinstance(b, dict)}

            for book_key in self.bookmakers:
                book = books.get(book_key)
                if not book:
                    continue
                market = next(
                    (m for m in book.get('markets', []) if isinstance(m, dict) and m.get('key') == 'h2h'),
                    None,
                )
                if not market:
                    continue
                prices = {o.get('name'): o.get('price') for o in market.get('outcomes', []) if isinstance(o, dict)}
                try:
                    home_odds, away_odds = float(prices.get(home)), float(prices.get(away))
                except (TypeError, ValueError):
                    continue
                if not (np.isfinite(home_odds) and np.isfinite(away_odds) and home_odds > 1 and away_odds > 1):
                    continue

                records.append({
                    'odds_event_id': game.get('id'),
                    'commence_time': pd.to_datetime(game.get('commence_time'), utc=True, errors='coerce'),
                    'home_team': self._normalize_team_name(home),
                    'away_team': self._normalize_team_name(away),
                    'home_odds': home_odds,
                    'away_odds': away_odds,
                    'odds_bookmaker': book_key,
                    # When the bookmaker last moved this price, not when we fetched it.
                    'odds_timestamp': pd.to_datetime(
                        market.get('last_update') or book.get('last_update'), utc=True, errors='coerce'
                    ),
                })
                break

        return pd.DataFrame(records, columns=ODDS_COLUMNS) if records else _empty_odds_frame()

    def _normalize_team_name(self, team_name: str) -> str:
        """Convert full team names to NBA abbreviations."""
        name_mapping = {
            # Eastern Conference - Atlantic Division
            'Boston Celtics': 'BOS',
            'Brooklyn Nets': 'BKN',
            'New York Knicks': 'NYK',
            'Philadelphia 76ers': 'PHI',
            'Toronto Raptors': 'TOR',

            # Eastern Conference - Central Division
            'Chicago Bulls': 'CHI',
            'Cleveland Cavaliers': 'CLE',
            'Detroit Pistons': 'DET',
            'Indiana Pacers': 'IND',
            'Milwaukee Bucks': 'MIL',

            # Eastern Conference - Southeast Division
            'Atlanta Hawks': 'ATL',
            'Charlotte Hornets': 'CHA',
            'Miami Heat': 'MIA',
            'Orlando Magic': 'ORL',
            'Washington Wizards': 'WAS',

            # Western Conference - Northwest Division
            'Denver Nuggets': 'DEN',
            'Minnesota Timberwolves': 'MIN',
            'Oklahoma City Thunder': 'OKC',
            'Portland Trail Blazers': 'POR',
            'Utah Jazz': 'UTA',

            # Western Conference - Pacific Division
            'Golden State Warriors': 'GSW',
            'Los Angeles Clippers': 'LAC',
            'Los Angeles Lakers': 'LAL',
            'Phoenix Suns': 'PHX',
            'Sacramento Kings': 'SAC',

            # Western Conference - Southwest Division
            'Dallas Mavericks': 'DAL',
            'Houston Rockets': 'HOU',
            'Memphis Grizzlies': 'MEM',
            'New Orleans Pelicans': 'NOP',
            'San Antonio Spurs': 'SAS'
        }

        return name_mapping.get(team_name, team_name[:3].upper())

    def merge_games_with_odds(self, games_df: pd.DataFrame, odds_df: pd.DataFrame = None) -> pd.DataFrame:
        """Merge game schedule with current odds.

        Without real odds, simulated odds are used for development; they carry no
        timestamp, so the betting guardrails never size them.
        """
        if odds_df is None or odds_df.empty:
            return self._add_simulated_odds(games_df)
        return attach_odds_to_games(games_df, odds_df)

    def _add_simulated_odds(self, games_df: pd.DataFrame, missing_only: bool = False) -> pd.DataFrame:
        """Add deterministic realistic odds for development/fallback."""
        games_with_odds = games_df.copy()

        for idx, game in games_with_odds.iterrows():
            # Skip if odds already exist and we're only filling missing
            if missing_only and not pd.isna(game.get('home_odds')):
                continue

            # Use a stable sequence of realistic NBA odds for reproducible behavior
            base_odds = 1.95 + (idx % 3) * 0.1
            home_advantage = 0.1  # Home teams typically favored

            games_with_odds.loc[idx, 'home_odds'] = base_odds - home_advantage
            games_with_odds.loc[idx, 'away_odds'] = base_odds + home_advantage

        return games_with_odds

    def get_games_with_odds(self, target_date: date = None) -> pd.DataFrame:
        """Get complete game data with current odds."""
        from ingest.live_data_fetcher import LiveNBADataFetcher

        if target_date is None:
            target_date = date.today()

        # Get games for target date

        # Get game schedule
        fetcher = LiveNBADataFetcher()
        games = fetcher.get_todays_games(target_date)

        if games.empty:
            return pd.DataFrame()
        
        # Get current odds
        odds = self.get_current_nba_odds()

        # Merge games with odds
        complete_data = self.merge_games_with_odds(games, odds)

        return complete_data
