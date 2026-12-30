"""
Feature Engineering for NBA Betting Model

This module combines game data, team stats, and odds data to create features
for machine learning models predicting NBA moneyline outcomes.

Data Sources:
- Games: CSV from Kaggle NBA dataset (via ingest_games_new.py)
- Team Stats: Basketball Reference season stats (via ingest_team_stats.py)
- Odds: The Odds API real-time odds (via ingest_odds.py)
"""

import logging
import polars as pl
from pathlib import Path
from datetime import date, datetime
from typing import Dict, Optional
import yaml

logger = logging.getLogger(__name__)

# First season trained on (start year). Earlier eras scored very differently.
DEFAULT_MIN_SEASON = 2015


class FeatureEngineer:
    """Feature engineering class for NBA betting model"""

    def __init__(self, config_path: Optional[Path] = None):
        self.config = self._load_config(config_path)
        self.data_paths = self._setup_paths()

    def _load_config(self, config_path: Optional[Path]) -> Dict:
        """Load configuration from YAML files"""
        if config_path and config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        # Default configuration
        return {
            'lookback_games': 10,
            'season_lookback_games': 5,
            'min_games_for_rolling': 3,
            'feature_engineering': {
                'include_team_stats': True,
                'include_odds': True,
                'include_rest_days': True,
                'include_home_advantage': True,
                'include_season_trends': True
            }
        }

    def _setup_paths(self) -> Dict[str, Path]:
        """Setup data paths"""
        project_root = Path(__file__).parent.parent.parent
        return {
            'games': project_root / 'data' / 'processed' / 'games_2020_2023.csv',
            'team_stats_dir': project_root / 'data' / 'raw',
            'odds': project_root / 'data' / 'raw' / 'odds_basketball_nba_us.csv',
            'output': project_root / 'data' / 'processed'
        }

    def load_games_data(self, path: Optional[Path] = None) -> pl.DataFrame:
        """Load and clean games data from CSV with optimized performance."""
        path = Path(path) if path is not None else self.data_paths['games']
        if not path.exists():
            raise FileNotFoundError(f"Games data not found at {path}")

        # Read scores as decimal-friendly floats so values like 96.0 parse cleanly.
        # They are validated as integer-like before being cast to Int16 to avoid silent corruption.
        df = pl.read_csv(
            path,
            schema_overrides={
                'game_id': pl.Utf8,
                'pts_home': pl.Float32,
                'pts_away': pl.Float32,
                'season': pl.Int16,
            }
        )

        for column_name in ('pts_home', 'pts_away'):
            non_integral = df.filter(
                pl.col(column_name).is_not_null(),
                (pl.col(column_name) - pl.col(column_name).round(0)).abs() > 1e-6,
            )
            if non_integral.height:
                bad_values = non_integral.get_column(column_name).head(5).to_list()
                raise ValueError(
                    f"{column_name} contains non-integer scores: {bad_values}. "
                    "Values must be integer-like (e.g. 96.0 is valid, 96.5 is not)."
                )

        # Clean and standardize
        df = df.with_columns([
            # Parse game date ("2024-01-10" or Kaggle's "2024-01-10 00:00:00")
            pl.col("game_date").cast(pl.Utf8).str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d").alias("game_date"),

            # Create unique game identifier
            pl.col("game_id").cast(pl.Utf8).alias("game_id"),

            # Standardize team names (use strip_chars for polars)
            pl.col("team_name_home").str.strip_chars().alias("team_name_home"),
            pl.col("team_name_away").str.strip_chars().alias("team_name_away"),

            # Preserve integer score values after validation
            pl.col("pts_home").cast(pl.Int16).alias("pts_home"),
            pl.col("pts_away").cast(pl.Int16).alias("pts_away"),

            # Create win indicators
            (pl.col("pts_home") > pl.col("pts_away")).alias("home_win"),
            (pl.col("pts_away") > pl.col("pts_home")).alias("away_win"),

            # Calculate point differential
            (pl.col("pts_home") - pl.col("pts_away")).alias("point_diff")
        ])

        logger.info("✓ Games: %s records", len(df))
        return df

    def create_team_game_features(self, games_df) -> pl.DataFrame:
        """Create features by exploding games into team-level records"""

        
        # Convert pandas DataFrame to polars if needed
        if hasattr(games_df, 'columns') and not hasattr(games_df, 'select'):
            # This is a pandas DataFrame, convert to polars
            import pandas as pd
            if isinstance(games_df, pd.DataFrame):
                games_df = pl.from_pandas(games_df)

        # Create home team records
        home_games = games_df.select([
            pl.col("game_id"),
            pl.col("game_date"),
            pl.col("season_id"),
            pl.col("team_name_home").alias("team_name"),
            pl.col("team_abbreviation_home").alias("team_abbrev"),
            pl.lit("home").alias("venue"),
            pl.col("pts_home").alias("pts_for"),
            pl.col("pts_away").alias("pts_against"),
            pl.col("home_win").alias("win"),

            # Advanced stats if available
            pl.col("fg_pct_home").alias("fg_pct"),
            pl.col("fg3_pct_home").alias("fg3_pct"),
            pl.col("ft_pct_home").alias("ft_pct"),
            pl.col("reb_home").alias("rebounds"),
            pl.col("ast_home").alias("assists"),
            pl.col("stl_home").alias("steals"),
            pl.col("blk_home").alias("blocks"),
            pl.col("tov_home").alias("turnovers"),

            # Opponent info
            pl.col("team_name_away").alias("opponent"),
            pl.col("team_abbreviation_away").alias("opp_abbrev")
        ])

        # Create away team records
        away_games = games_df.select([
            pl.col("game_id"),
            pl.col("game_date"),
            pl.col("season_id"),
            pl.col("team_name_away").alias("team_name"),
            pl.col("team_abbreviation_away").alias("team_abbrev"),
            pl.lit("away").alias("venue"),
            pl.col("pts_away").alias("pts_for"),
            pl.col("pts_home").alias("pts_against"),
            pl.col("away_win").alias("win"),

            # Advanced stats
            pl.col("fg_pct_away").alias("fg_pct"),
            pl.col("fg3_pct_away").alias("fg3_pct"),
            pl.col("ft_pct_away").alias("ft_pct"),
            pl.col("reb_away").alias("rebounds"),
            pl.col("ast_away").alias("assists"),
            pl.col("stl_away").alias("steals"),
            pl.col("blk_away").alias("blocks"),
            pl.col("tov_away").alias("turnovers"),

            # Opponent info
            pl.col("team_name_home").alias("opponent"),
            pl.col("team_abbreviation_home").alias("opp_abbrev")
        ])

        # Combine and sort
        team_games = pl.concat([home_games, away_games])
        team_games = team_games.sort(["team_name", "game_date"])

        # Calculate derived features
        team_games = team_games.with_columns([
            # Point differential
            (pl.col("pts_for") - pl.col("pts_against")).alias("point_diff"),

            # Win as numeric
            pl.col("win").cast(pl.Float32).alias("win_numeric"),

            # Home advantage indicator
            (pl.col("venue") == "home").alias("is_home")
        ])

        logger.info("✓ Team records: %s", len(team_games))
        return team_games

    def create_rolling_features(self, team_games: pl.DataFrame,
                              lookback: int = None) -> pl.DataFrame:
        """Create rolling statistics for each team with optimized window operations."""

        if lookback is None:
            lookback = self.config.get('lookback_games', 10)

        # Sort by team and date for optimal window operations
        team_games = team_games.sort(["team_name", "game_date"])

        # Create rolling features using vectorized window functions
        # Group operations by categories to reduce multiple passes through data
        basic_stats = [
            pl.col("pts_for").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_pts_last_{lookback}"),
            pl.col("pts_against").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_pts_allowed_last_{lookback}"),
            pl.col("point_diff").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_point_diff_last_{lookback}"),
            pl.col("win_numeric").shift(1).rolling_mean(lookback).over("team_name").alias(f"win_pct_last_{lookback}"),
        ]
        
        shooting_stats = [
            pl.col("fg_pct").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_fg_pct_last_{lookback}"),
            pl.col("fg3_pct").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_fg3_pct_last_{lookback}"),
            pl.col("ft_pct").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_ft_pct_last_{lookback}"),
        ]
        
        advanced_stats = [
            pl.col("rebounds").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_rebounds_last_{lookback}"),
            pl.col("assists").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_assists_last_{lookback}"),
            pl.col("turnovers").shift(1).rolling_mean(lookback).over("team_name").alias(f"avg_turnovers_last_{lookback}"),
        ]
        
        recent_form = [
            pl.col("win_numeric").shift(1).rolling_mean(5).over("team_name").alias("win_pct_last_5"),
            pl.col("point_diff").shift(1).rolling_mean(5).over("team_name").alias("avg_point_diff_last_5"),
        ]

        # Apply all rolling calculations in single operation for better performance
        rolling_features = team_games.with_columns(
            basic_stats + shooting_stats + advanced_stats + recent_form + [
                # Home/Away splits - optimized conditional logic
                pl.when(pl.col("venue") == "home")
                  .then(pl.col("win_numeric").shift(1))
                  .otherwise(None)
                  .rolling_mean(lookback).over("team_name").alias(f"home_win_pct_last_{lookback}"),

                pl.when(pl.col("venue") == "away")
                  .then(pl.col("win_numeric").shift(1))
              .otherwise(None)
              .rolling_mean(lookback).over("team_name").alias(f"away_win_pct_last_{lookback}"),

            # Games count for validation
            # Number of earlier games for this team (0 on its first game)
            (pl.col("game_id").cum_count().over("team_name") - 1).cast(pl.Int32).alias("games_played")
        ])

        logger.info("✓ Rolling features: %sg lookback", lookback)
        return rolling_features

    def add_rest_days(self, team_games: pl.DataFrame) -> pl.DataFrame:
        """Calculate rest days between games for each team, restarting each season."""
        team_games = team_games.sort(["team_name", "game_date"])
        team_games = team_games.with_columns([
            # Days since the team's previous game in the same season (no off-season gaps)
            (pl.col("game_date") - pl.col("game_date").shift(1)).over(["team_name", "season_id"])
            .dt.total_days().alias("rest_days")
        ])

        # Fill first game of season with reasonable default
        team_games = team_games.with_columns([
            pl.col("rest_days").fill_null(2).alias("rest_days")  # Assume 2 days rest for first game
        ])

        return team_games

    def add_season_trends(self, team_games: pl.DataFrame) -> pl.DataFrame:
        """Add season-long trend features"""
        team_games = team_games.sort(["team_name", "game_date"])
        season = ["team_name", "season_id"]

        def season_to_date_mean(column: str) -> pl.Expr:
            # Mean over this season's *earlier* games only; null on the season's first game.
            # (A plain .mean().over(...) would average the whole season, future games included.)
            return (pl.col(column).cum_sum() / pl.col(column).cum_count()).shift(1).over(season)

        team_games = team_games.with_columns([
            # Season win percentage (excluding current and later games)
            season_to_date_mean("win_numeric").alias("season_win_pct"),

            # Season averages
            season_to_date_mean("pts_for").alias("season_avg_pts"),
            season_to_date_mean("pts_against").alias("season_avg_pts_allowed"),

            # Game number in season
            pl.col("game_date").rank().over(["team_name", "season_id"]).alias("game_number_in_season")
        ])

        return team_games

    def prepare_final_features(self, team_games: pl.DataFrame) -> pl.DataFrame:
        """Prepare final feature matrix for modeling"""


        # Filter out games without sufficient history
        min_games = self.config.get('min_games_for_rolling', 3)
        filtered = team_games.filter(pl.col("games_played") >= min_games)

        # Create target variable (for training)
        filtered = filtered.with_columns([
            pl.col("win").alias("target_win")
        ])

        # Select features for modeling
        feature_columns = [
            "game_id", "game_date", "team_name", "opponent", "venue", "is_home",
            "target_win",

            # Rolling performance features
            f"avg_pts_last_{self.config.get('lookback_games', 10)}",
            f"avg_pts_allowed_last_{self.config.get('lookback_games', 10)}",
            f"avg_point_diff_last_{self.config.get('lookback_games', 10)}",
            f"win_pct_last_{self.config.get('lookback_games', 10)}",

            # Recent form
            "win_pct_last_5",
            "avg_point_diff_last_5",

            # Rest and schedule
            "rest_days",
            "game_number_in_season",

            # Season context
            "season_win_pct",
            "season_avg_pts",
            "season_avg_pts_allowed"
        ]

        # Only include columns that exist
        available_columns = [col for col in feature_columns if col in filtered.columns]
        features = filtered.select(available_columns)

        logger.info("✓ Features: %s records, %s cols", len(features), len(available_columns))
        return features

    def load_game_history(self, paths: Optional[list] = None) -> pl.DataFrame:
        """Load every processed games file (``games_*.csv``) into one completed-games table.

        Later files win when the same game appears twice. Each team code gets
        the team name of its most recent game. Raises FileNotFoundError
        when there are no games files.
        """
        if paths is None:
            paths = sorted(self.data_paths['output'].glob('games_*.csv'))
        paths = [Path(p) for p in paths]
        if not paths:
            raise FileNotFoundError(f"No games_*.csv files in {self.data_paths['output']}")

        frames = [self.load_games_data(path) for path in paths]
        history = pl.concat(frames, how='diagonal_relaxed')
        history = history.unique(subset=['game_id'], keep='last').sort(['game_date', 'game_id'])

        # Sources spell some teams differently ("LA Clippers" / "Los Angeles
        # Clippers"). Features group by team name, so give each team code the
        # name of its most recent game; otherwise its games would split in two.
        sides = [
            history.select(pl.col('game_date'), pl.col(f'team_abbreviation_{side}').alias('abbrev'),
                           pl.col(f'team_name_{side}').alias('name'))
            for side in ('home', 'away')
        ]
        latest_names = (pl.concat(sides).drop_nulls().sort('game_date')
                        .group_by('abbrev').agg(pl.col('name').last()))
        for side in ('home', 'away'):
            history = (history.join(latest_names.rename({'abbrev': f'team_abbreviation_{side}',
                                                         'name': '_latest_name'}),
                                    on=f'team_abbreviation_{side}', how='left')
                       .with_columns(pl.coalesce('_latest_name', f'team_name_{side}').alias(f'team_name_{side}'))
                       .drop('_latest_name'))
        logger.info("✓ Game history: %s games through %s", history.height, history['game_date'].max())
        return history

    def matchup_features(self, history: pl.DataFrame, home_abbrev: str, away_abbrev: str,
                         game_date) -> Optional[Dict]:
        """Features for an upcoming game, computed exactly as in training.

        The upcoming game is appended to the completed-games ``history`` with no
        result and run through the same feature steps, so every feature uses only
        games played before ``game_date``. Returns ``None`` when either team has no
        earlier games. Otherwise returns ``home`` and ``away`` feature dicts plus
        each team's ``*_as_of`` (date of its last completed game).
        """
        game_date = pl.Series([game_date]).cast(pl.Date)[0]
        past = history.filter(pl.col('game_date') < game_date)

        teams = {}
        for side, abbrev in (('home', home_abbrev), ('away', away_abbrev)):
            played = past.filter(
                (pl.col('team_abbreviation_home') == abbrev) | (pl.col('team_abbreviation_away') == abbrev)
            ).sort('game_date')
            if played.is_empty():
                logger.warning("No completed games for %s before %s", abbrev, game_date)
                return None
            last = played.row(-1, named=True)
            is_home = last['team_abbreviation_home'] == abbrev
            teams[side] = {
                'abbrev': abbrev,
                'name': last['team_name_home'] if is_home else last['team_name_away'],
                'season_id': last['season_id'],
                'last_date': last['game_date'],
            }

        # A gap of more than ~4 months means a new season has started.
        latest = max(teams['home']['last_date'], teams['away']['last_date'])
        season_id = max(teams['home']['season_id'], teams['away']['season_id'])
        if (game_date - latest).days > 120:
            season_id = season_id + 1

        upcoming = pl.DataFrame([{
            'game_id': '__upcoming__',
            'game_date': game_date,
            'season_id': season_id,
            'team_name_home': teams['home']['name'],
            'team_name_away': teams['away']['name'],
            'team_abbreviation_home': home_abbrev,
            'team_abbreviation_away': away_abbrev,
        }])
        involved = past.filter(
            pl.col('team_name_home').is_in([teams['home']['name'], teams['away']['name']])
            | pl.col('team_name_away').is_in([teams['home']['name'], teams['away']['name']])
        )
        combined = pl.concat([involved, upcoming], how='diagonal_relaxed')

        team_games = self.create_team_game_features(combined)
        team_games = self.create_rolling_features(team_games)
        team_games = self.add_rest_days(team_games)
        team_games = self.add_season_trends(team_games)
        rows = team_games.filter(pl.col('game_id') == '__upcoming__')

        result = {}
        for side in ('home', 'away'):
            row = rows.filter(pl.col('team_name') == teams[side]['name']).row(0, named=True)
            row['is_home'] = side == 'home'
            result[side] = row
            result[f'{side}_as_of'] = teams[side]['last_date']
        return result

    def build_features(self, output_file: str = None, min_season: Optional[int] = None) -> pl.DataFrame:
        """Build training features from every games file (``games_*.csv``).

        Features are computed over the full history, the same way live features
        are, then only games from ``min_season`` (a season's start year, e.g. 2015
        for 2015-16; config ``min_season``) onward are kept. Scoring levels have
        changed too much across eras for older seasons to train on, but their
        games still feed the rolling stats of the first kept games.
        """
        logger.info("🏀 Feature Engineering Pipeline")
        if min_season is None:
            min_season = int(self.config.get('min_season', DEFAULT_MIN_SEASON))

        # Load data
        games_df = self.load_game_history()

        # Create team-game level features
        team_games = self.create_team_game_features(games_df)

        # Add rolling features
        team_games = self.create_rolling_features(team_games)

        # Add additional features
        team_games = self.add_rest_days(team_games)
        team_games = self.add_season_trends(team_games)

        # Prepare final feature matrix
        features = self.prepare_final_features(team_games)
        features = features.filter(pl.col('game_date') >= date(min_season, 8, 1))
        logger.info("✓ Training seasons: %s-%s onward", min_season, str(min_season + 1)[-2:])

        # Save results
        if output_file is None:
            output_file = self.data_paths['output'] / 'nba_features.parquet'

        features.write_parquet(output_file)

        # Save metadata
        metadata = {
            'created_at': datetime.now().isoformat(),
            'config': self.config,
            'records': len(features),
            'min_season': min_season,
            'features': features.columns,
            'date_range': {
                'start': str(features['game_date'].min()),
                'end': str(features['game_date'].max())
            }
        }

        metadata_file = str(output_file).replace('.parquet', '_metadata.yml')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            yaml.dump(metadata, f, default_flow_style=False)

        logger.info("✅ Features complete: %s records, %s cols", len(features), len(features.columns))

        return features


def build_features(config_path: Optional[Path] = None,
                  output_file: Optional[str] = None, min_season: Optional[int] = None) -> pl.DataFrame:
    """Convenience function to run feature engineering"""
    engineer = FeatureEngineer(config_path)
    return engineer.build_features(output_file, min_season=min_season)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

    parser = argparse.ArgumentParser(description="NBA Feature Engineering Pipeline")
    parser.add_argument("--config", type=Path, help="Path to config YAML file")
    parser.add_argument("--output", type=str, help="Output file path")
    parser.add_argument("--lookback", type=int, default=10, help="Lookback games for rolling features")
    parser.add_argument("--min-season", type=int, default=None,
                        help=f"First training season's start year (default {DEFAULT_MIN_SEASON})")

    args = parser.parse_args()

    # Override config with command line args
    if args.config and args.config.exists():
        config_path = args.config
    else:
        config_path = None

    features = build_features(config_path, args.output, min_season=args.min_season)
    logger.info("\n📋 Sample features:")
    logger.info("%s", features.head().to_pandas().to_string())
