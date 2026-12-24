"""
Today's games come from ESPN first, with NBA team codes. No network access.
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from ingest.live_data_fetcher import LiveNBADataFetcher  # noqa: E402

ESPN = {'events': [{
    'id': '401910170', 'date': '2026-12-24T00:30Z',
    'competitions': [{'competitors': [
        {'homeAway': 'home', 'team': {'abbreviation': 'GS'}},
        {'homeAway': 'away', 'team': {'abbreviation': 'NY'}},
    ], 'status': {'type': {'name': 'STATUS_SCHEDULED'}}, 'venue': {'fullName': 'Chase Center'}}],
}]}


def _fetcher(body):
    fetcher = LiveNBADataFetcher()
    response = MagicMock()
    response.json.return_value = body
    fetcher.session.get = MagicMock(return_value=response)
    return fetcher


def test_games_come_from_espn_with_nba_codes():
    fetcher = _fetcher(ESPN)
    with patch('ingest.live_data_fetcher.scoreboard.ScoreBoard') as nba:
        games = fetcher.get_todays_games(date(2026, 12, 23))

    nba.assert_not_called()
    assert games.loc[0, ['game_id', 'home_team', 'away_team']].tolist() == ['401910170', 'GSW', 'NYK']
    assert fetcher.session.get.call_args.kwargs['params'] == {'dates': '20261223'}
    assert fetcher.session.get.call_args.args[0].startswith('https://')


def test_no_espn_games_on_another_day_does_not_use_todays_nba_board():
    fetcher = _fetcher({'events': []})
    with patch('ingest.live_data_fetcher.scoreboard.ScoreBoard') as nba:
        games = fetcher.get_todays_games(date.today() + timedelta(days=3))

    nba.assert_not_called()
    assert games.empty


def test_nba_board_failure_today_returns_no_games_quietly():
    fetcher = _fetcher({'events': []})
    with patch('ingest.live_data_fetcher.scoreboard.ScoreBoard', side_effect=ValueError("403")):
        assert fetcher.get_todays_games(date.today()).empty
