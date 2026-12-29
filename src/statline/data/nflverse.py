"""Fetch nflverse tables, keep the regular season and fantasy positions, cache as parquet.

Each table has a pure `clean_*` function (tested on fixtures) and a `load_*` wrapper
that adds the network fetch and the per-season cache.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

POSITIONS = ("QB", "RB", "WR", "TE")
CACHE_DIR = Path("data/raw")

WEEKLY_COLUMNS = {
    "player_id": "player_id",
    "player_display_name": "name",
    "position": "position",
    "team": "team",
    "opponent_team": "opponent",
    "season": "season",
    "week": "week",
    "fantasy_points_ppr": "ppr_points",
    "attempts": "pass_attempts",
    "carries": "carries",
    "targets": "targets",
    "receptions": "receptions",
    "receiving_air_yards": "air_yards",
    "target_share": "target_share",
    "air_yards_share": "air_yards_share",
}

SNAP_COLUMNS = {
    "pfr_player_id": "pfr_id",
    "season": "season",
    "week": "week",
    "team": "team",
    "offense_pct": "snap_share",
}

ROSTER_COLUMNS = {
    "gsis_id": "player_id",
    "pfr_id": "pfr_id",
    "season": "season",
    "birth_date": "birth_date",
    "rookie_year": "rookie_year",
}

SCHEDULE_COLUMNS = [
    "season",
    "week",
    "home_team",
    "away_team",
    "spread_line",
    "total_line",
    "home_rest",
    "away_rest",
    "roof",
]

# schedules keep a relocated team's old code; player stats use the current one
SCHEDULE_TEAM_CODES = {"OAK": "LV", "SD": "LAC"}

ROSTER_STATUS_COLUMNS = {
    "gsis_id": "player_id",
    "team": "team",
    "week": "week",
    "status": "roster_status",
}

INJURY_COLUMNS = {
    "gsis_id": "player_id",
    "week": "week",
    "report_status": "report_status",
    "report_primary_injury": "injury",
}


def clean_weekly(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[(raw["season_type"] == "REG") & raw["position"].isin(POSITIONS)]
    return df[list(WEEKLY_COLUMNS)].rename(columns=WEEKLY_COLUMNS).reset_index(drop=True)


def clean_snaps(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[(raw["game_type"] == "REG") & raw["position"].isin(POSITIONS)]
    return df[list(SNAP_COLUMNS)].rename(columns=SNAP_COLUMNS).reset_index(drop=True)


def clean_rosters(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (player, season); rows without an nflverse ID cannot be joined."""
    df = raw[raw["position"].isin(POSITIONS) & raw["gsis_id"].notna() & (raw["gsis_id"] != "")]
    df = df[list(ROSTER_COLUMNS)].rename(columns=ROSTER_COLUMNS)
    return df.drop_duplicates(["player_id", "season"]).reset_index(drop=True)


def clean_schedules(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["game_type"] == "REG"]
    teams = ["home_team", "away_team"]
    df = df[SCHEDULE_COLUMNS].reset_index(drop=True)
    df[teams] = df[teams].replace(SCHEDULE_TEAM_CODES)
    return df


def clean_roster_status(raw: pd.DataFrame) -> pd.DataFrame:
    """Regular-season weekly roster status per player; rows without an nflverse ID are dropped."""
    df = raw[(raw["game_type"] == "REG") & raw["gsis_id"].notna() & (raw["gsis_id"] != "")]
    return (
        df[list(ROSTER_STATUS_COLUMNS)].rename(columns=ROSTER_STATUS_COLUMNS).reset_index(drop=True)
    )


def clean_injuries(raw: pd.DataFrame) -> pd.DataFrame:
    """Regular-season injury reports that carry a game status (Out/Doubtful/Questionable)."""
    df = raw[(raw["game_type"] == "REG") & raw["gsis_id"].notna() & raw["report_status"].notna()]
    return df[list(INJURY_COLUMNS)].rename(columns=INJURY_COLUMNS).reset_index(drop=True)


def load_weekly(seasons: Iterable[int], *, refresh: bool = False) -> pd.DataFrame:
    fetch = lambda s: nfl.load_player_stats(seasons=[s], summary_level="week").to_pandas()  # noqa: E731
    return _load("weekly", seasons, fetch, clean_weekly, refresh, WEEKLY_COLUMNS.values())


def load_snaps(seasons: Iterable[int], *, refresh: bool = False) -> pd.DataFrame:
    fetch = lambda s: nfl.load_snap_counts(seasons=[s]).to_pandas()  # noqa: E731
    return _load("snaps", seasons, fetch, clean_snaps, refresh, SNAP_COLUMNS.values())


def load_rosters(seasons: Iterable[int], *, refresh: bool = False) -> pd.DataFrame:
    fetch = lambda s: nfl.load_rosters(seasons=[s]).to_pandas()  # noqa: E731
    return _load("rosters", seasons, fetch, clean_rosters, refresh, ROSTER_COLUMNS.values())


def load_schedules(seasons: Iterable[int], *, refresh: bool = False) -> pd.DataFrame:
    fetch = lambda s: nfl.load_schedules([s]).to_pandas()  # noqa: E731
    return _load("schedules", seasons, fetch, clean_schedules, refresh, SCHEDULE_COLUMNS)


def load_roster_status(season: int) -> pd.DataFrame:
    """Always a fresh download: roster status changes every week."""
    return clean_roster_status(nfl.load_rosters_weekly([season]).to_pandas())


def load_injuries(season: int) -> pd.DataFrame:
    """Always a fresh download: injury reports are republished every week."""
    return clean_injuries(nfl.load_injuries([season]).to_pandas())


def load_schedule(season: int) -> pd.DataFrame:
    """Always a fresh download: the current season's scores change every week."""
    return nfl.load_schedules([season]).to_pandas()


def completed_weeks(schedule: pd.DataFrame) -> int:
    """Largest regular-season week w with every game through w scored; 0 if none."""
    games = schedule[schedule["game_type"] == "REG"]
    played = games["home_score"].notna() & games["away_score"].notna()
    unfinished = games.loc[~played, "week"]
    last_week = games["week"].max() if len(games) else 0
    if unfinished.empty:
        return int(last_week)
    return int(unfinished.min()) - 1


def _load(
    name: str,
    seasons: Iterable[int],
    fetch: Callable[[int], pd.DataFrame],
    clean: Callable[[pd.DataFrame], pd.DataFrame],
    refresh: bool,
    expected: Iterable[str],
) -> pd.DataFrame:
    """Cache per season so a new week only re-downloads the current season (refresh=True)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    columns = set(expected)
    frames = []
    for season in seasons:
        path = CACHE_DIR / f"{name}_{season}.parquet"
        cached = None if refresh or not path.exists() else pd.read_parquet(path)
        # a cache written before a column was added would silently yield nulls
        if cached is None or not columns <= set(cached.columns):
            clean(fetch(season)).to_parquet(path, index=False)
            cached = pd.read_parquet(path)
        frames.append(cached)
    return pd.concat(frames, ignore_index=True)
