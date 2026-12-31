"""
Save closing moneylines for open bets, for closing-line value (CLV).

The Odds API charges extra for past prices, and ESPN drops a game's odds once it
is final. While a game is still scheduled, ESPN's scoreboard shows DraftKings'
current moneyline. Running this a few times before tip-off saves that price on
each open bet; each run overwrites the last, so the last snapshot before the
game starts is the close.

    poetry run python src/ingest/closing_odds.py          # today's games

Schedule it every 15-30 minutes on game evenings (e.g. 18:00-22:30 US/Eastern).
ESPN requests are free; no Odds API requests are used.
"""

import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.realtime_odds_integration import _team_code  # noqa: E402
from ingest.update_game_results import fetch_scoreboard  # noqa: E402
from tracking.bet_log import record_closing_odds  # noqa: E402

logger = logging.getLogger(__name__)


def american_to_decimal(price) -> Optional[float]:
    """"+289" -> 3.89, "-407" -> 1.2457, "EVEN" -> 2.0; None when unparseable."""
    text = str(price or '').strip().upper()
    if text in ('EVEN', 'EV', 'PK'):
        return 2.0
    try:
        value = float(text.replace('+', ''))
    except ValueError:
        return None
    if value >= 100:
        return 1 + value / 100
    if value <= -100:
        return 1 + 100 / -value
    return None


def scoreboard_moneylines(board: dict, day: date, now: Optional[datetime] = None) -> pd.DataFrame:
    """Current moneylines of games on ``day`` that have not started, in decimal odds."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    rows = []
    for event in board.get('events', []):
        status = (event.get('status') or {}).get('type') or {}
        start = pd.to_datetime(event.get('date'), utc=True, errors='coerce')
        if status.get('state') != 'pre' or pd.isna(start) or start <= now:
            continue
        competition = (event.get('competitions') or [{}])[0]
        teams = {c.get('homeAway'): _team_code((c.get('team') or {}).get('abbreviation', ''))
                 for c in competition.get('competitors', [])}
        for odds in competition.get('odds') or []:
            moneyline = odds.get('moneyline') or {}
            home = american_to_decimal(((moneyline.get('home') or {}).get('close') or {}).get('odds'))
            away = american_to_decimal(((moneyline.get('away') or {}).get('close') or {}).get('odds'))
            if home and away and teams.get('home') and teams.get('away'):
                rows.append({
                    'game_id': str(event.get('id')), 'game_date': day,
                    'home_team': teams['home'], 'away_team': teams['away'],
                    'home_odds': home, 'away_odds': away, 'commence_time': start,
                    'bookmaker': ((odds.get('provider') or {}).get('name') or '').lower(),
                })
                break  # first (highest-priority) provider with both sides
    return pd.DataFrame(rows, columns=['game_id', 'game_date', 'home_team', 'away_team',
                                       'home_odds', 'away_odds', 'commence_time', 'bookmaker'])


def snapshot_closing_odds(day: Optional[date] = None, db_path: Optional[Path] = None,
                          fetch: Callable[[date], dict] = fetch_scoreboard, now=None) -> int:
    """Save current pre-game prices for ``day``'s open bets. Returns bets updated."""
    day = day or datetime.now(timezone.utc).astimezone(_eastern()).date()
    now = now or datetime.now(timezone.utc)
    lines = scoreboard_moneylines(fetch(day), day, now=now)
    logger.info("Closing odds: %s game(s) not started with prices on %s", len(lines), day)
    return record_closing_odds(lines, db_path=db_path, now=now)


def _eastern():
    from zoneinfo import ZoneInfo
    return ZoneInfo('America/New_York')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
    snapshot_closing_odds()
