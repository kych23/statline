"""Training/prediction table: one row per (player, season, as-of week t).

t is the number of regular-season weeks completed. Features use only prior seasons,
this season's weeks <= t and week t+1's pre-game schedule info; targets use weeks > t.
t = 0 is preseason.
"""

from collections.abc import Iterable

import pandas as pd

L3_GAMES = 3
SEASON_START = "09-01"  # month-day used to compute age

STAT_RATES = {  # weekly column -> per-game feature suffix
    "ppr_points": "ppg",
    "targets": "targets_pg",
    "carries": "carries_pg",
    "pass_attempts": "pass_att_pg",
    "target_share": "target_share",
    "snap_share": "snap_share",
}
L3_STATS = ["ppr_points", "targets", "carries", "snap_share"]
PREV_STATS = ["ppr_points", "targets", "carries", "target_share"]

TARGET_COLUMNS = ["ros_ppg", "ros_games", "next_ppr"]


def attach_snap_share(
    weekly: pd.DataFrame, snaps: pd.DataFrame, rosters: pd.DataFrame
) -> pd.DataFrame:
    """Join snap share onto weekly stats. Snaps are keyed by PFR ID; rosters from any
    season bridge it to the nflverse player_id (same-season-only leaves ~4% more unmapped)."""
    bridge = rosters.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")
    mapped = snaps.assign(player_id=snaps["pfr_id"].map(bridge["player_id"]))
    mapped = mapped.dropna(subset=["player_id"])[["player_id", "season", "week", "snap_share"]]
    return weekly.merge(mapped, on=["player_id", "season", "week"], how="left")


def build_features(
    games: pd.DataFrame,
    rosters: pd.DataFrame,
    schedule: pd.DataFrame,
    seasons: Iterable[int],
    max_week: int = 14,
) -> pd.DataFrame:
    """`games` is weekly stats with snap_share attached (one row per player-game);
    `schedule` is cleaned schedules (one row per game)."""
    team_games = _team_games(schedule)
    tables = [
        _season_rows(games, rosters, team_games, season, t)
        for season in seasons
        for t in range(max_week + 1)
    ]
    return pd.concat(tables, ignore_index=True)


def _season_rows(
    games: pd.DataFrame, rosters: pd.DataFrame, team_games: pd.DataFrame, season: int, t: int
) -> pd.DataFrame:
    this = games[games["season"] == season]
    past = this[this["week"] <= t].sort_values("week")
    future = this[this["week"] > t]
    prev = games[games["season"] == season - 1]

    players = pd.Index(past["player_id"].unique()).union(prev["player_id"].unique())
    if t > 0:  # mid-season, a player still has to be on the field this season to project
        players = players.intersection(this["player_id"].unique())
    out = pd.DataFrame(index=players.rename("player_id"))

    latest = pd.concat([prev, past]).sort_values(["season", "week"]).groupby("player_id").last()
    out = out.join(latest[["name", "position", "team"]])

    by_player = past.groupby("player_id")
    out["games_so_far"] = by_player.size()
    out = out.join(
        by_player[list(STAT_RATES)].mean().rename(columns=lambda c: f"std_{STAT_RATES[c]}")
    )
    l3 = by_player.tail(L3_GAMES).groupby("player_id")[L3_STATS].mean()
    out = out.join(l3.rename(columns=lambda c: f"l3_{STAT_RATES[c]}"))

    prev_by = prev.groupby("player_id")
    out["prev_games"] = prev_by.size()
    out = out.join(prev_by[PREV_STATS].mean().rename(columns=lambda c: f"prev_{STAT_RATES[c]}"))

    out = out.join(_bio(rosters, season))

    fut = future.groupby("player_id")["ppr_points"]
    out["ros_ppg"] = fut.mean()
    out["ros_games"] = fut.size()

    out[["games_so_far", "prev_games", "ros_games"]] = (
        out[["games_so_far", "prev_games", "ros_games"]].fillna(0).astype(int)
    )
    out = out[(out["games_so_far"] > 0) | (out["prev_games"] > 0)]

    out["next_week"] = t + 1
    out["next_ppr"] = this[this["week"] == t + 1].groupby("player_id")["ppr_points"].first()
    matchups = team_games[(team_games["season"] == season) & (team_games["week"] == t + 1)]
    out = out.join(matchups.set_index("team").drop(columns=["season", "week"]), on="team")
    out["next_bye"] = out["opponent"].isna()
    out = _join_defense(out, past, prev)
    out = out.rename(columns={"opponent": "next_opponent"})
    return out.reset_index().assign(season=season, as_of_week=t)


def _team_games(schedule: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, one from each team's side. Positive spread_line: home favored."""
    sides = []
    for side, other, is_home in (("home", "away", 1), ("away", "home", 0)):
        margin = schedule["spread_line"] if is_home else -schedule["spread_line"]
        sides.append(
            pd.DataFrame(
                {
                    "season": schedule["season"],
                    "week": schedule["week"],
                    "team": schedule[f"{side}_team"],
                    "opponent": schedule[f"{other}_team"],
                    "next_home": is_home,
                    "next_rest": schedule[f"{side}_rest"],
                    "next_dome": schedule["roof"].isin(["dome", "closed"]).astype(int),
                    "next_implied_total": (schedule["total_line"] + margin) / 2,
                }
            )
        )
    return pd.concat(sides, ignore_index=True)


def _join_defense(out: pd.DataFrame, past: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """PPR points the next opponent has allowed per week to the player's position."""

    def weekly_allowed(games: pd.DataFrame) -> pd.api.typing.SeriesGroupBy:
        allowed = games.groupby(["opponent", "position", "week"])["ppr_points"].sum()
        return allowed.groupby(["opponent", "position"])

    this_season = weekly_allowed(past).agg(["mean", "size"])
    this_season.columns = ["opp_allowed_pos", "opp_allowed_games"]
    out = out.join(this_season, on=["opponent", "position"])
    out = out.join(
        weekly_allowed(prev).mean().rename("opp_allowed_pos_prev"), on=["opponent", "position"]
    )
    out["opp_allowed_games"] = out["opp_allowed_games"].fillna(0).where(~out["next_bye"])
    return out


def _bio(rosters: pd.DataFrame, season: int) -> pd.DataFrame:
    """Age at season start and years of experience; any season's roster row will do."""
    r = rosters.sort_values("season").groupby("player_id").last()
    start = pd.Timestamp(f"{season}-{SEASON_START}")
    return pd.DataFrame(
        {
            "age": (start - r["birth_date"]).dt.days / 365.25,
            "years_exp": season - r["rookie_year"],
        }
    )
