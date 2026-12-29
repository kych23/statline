"""Projection file schema, kept import-light so the server can use it."""

import pandas as pd

OUTPUT_COLUMNS = [
    "player_id",
    "season",
    "name",
    "position",
    "team",
    "as_of_week",
    "p10",
    "p50",
    "p90",
    "built_on",  # ISO date (UTC) the projections were built
]

# Optional: added after the first release, so older files lack them and the server reads
# them as null. Display only; they must never feed model features.
STATUS_COLUMNS = ["availability", "injury", "status_as_of"]

# Optional like STATUS_COLUMNS: older files lack them.
NEXT_WEEK_COLUMNS = [
    "next_week",
    "next_opponent",
    "next_home",
    "next_bye",
    "next_p10",
    "next_p50",
    "next_p90",
]
FINAL_WEEK = 18

MIN_PLAYERS = 300  # a real build has ~600; fewer means a broken data pull
MIN_NEXT_WEEK_PLAYERS = 200  # well under MIN_PLAYERS: six teams can be on bye


def projection_problems(
    df: pd.DataFrame, expected_week: int, season: int | None = None
) -> list[str]:
    """Everything wrong with a projections frame, empty when it is fit to serve."""
    problems = []
    if len(df) < MIN_PLAYERS:
        problems.append(f"only {len(df)} rows, expected at least {MIN_PLAYERS}")
    quantiles = ["p10", "p50", "p90"]
    for column in quantiles:
        nulls = int(df[column].isna().sum())
        if nulls:
            problems.append(f"{nulls} null values in {column}")
    # Comparisons with NaN are False, so null rows are reported above, not here.
    crossed = int(((df["p10"] > df["p50"]) | (df["p50"] > df["p90"])).sum())
    if crossed:
        problems.append(f"{crossed} rows violate p10 <= p50 <= p90")
    weeks = sorted(df["as_of_week"].unique().tolist())
    if weeks != [expected_week]:
        problems.append(f"as_of_week is {weeks}, expected {expected_week}")
    if season is not None:
        seasons = sorted(df["season"].unique().tolist())
        if seasons != [season]:
            problems.append(f"season is {seasons}, expected {season}")
    return problems + _next_week_problems(df, expected_week)


def _next_week_problems(df: pd.DataFrame, expected_week: int) -> list[str]:
    missing = [c for c in NEXT_WEEK_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing weekly columns {missing}"]
    if expected_week >= FINAL_WEEK:
        return []
    problems = []
    wrong = int((~df["next_week"].eq(expected_week + 1).fillna(False).astype(bool)).sum())
    if wrong:
        problems.append(f"{wrong} rows have next_week other than {expected_week + 1}")
    playing = df[~df["next_bye"].fillna(False).astype(bool)]
    for column in ("next_p10", "next_p50", "next_p90"):
        nulls = int(playing[column].isna().sum())
        if nulls:
            problems.append(f"{nulls} non-bye rows have null {column}")
    crossed = (df["next_p10"] > df["next_p50"]) | (df["next_p50"] > df["next_p90"])
    if crossed.sum():
        problems.append(f"{int(crossed.sum())} rows violate next_p10 <= next_p50 <= next_p90")
    projected = int(playing["next_p50"].notna().sum())
    if projected < MIN_NEXT_WEEK_PLAYERS:
        problems.append(
            f"only {projected} weekly projections, expected at least {MIN_NEXT_WEEK_PLAYERS}"
        )
    return problems
