"""Build live projections, or print the walk-forward backtest table.

uv run python scripts/build.py --season 2026 --as-of-week 9
uv run python scripts/build.py --season 2026 --as-of-week latest
uv run python scripts/build.py --season 2026 --print-week
uv run python scripts/build.py --check data/projections.parquet --expect-week 9
uv run python scripts/build.py --backtest
uv run python scripts/build.py --backtest-weekly
"""

import argparse
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd

from statline.data.nflverse import (
    completed_weeks,
    load_injuries,
    load_roster_status,
    load_rosters,
    load_schedule,
    load_schedules,
    load_snaps,
    load_weekly,
)
from statline.features.build import attach_snap_share, build_features
from statline.model.evaluate import (
    BASELINES,
    ROS_MAX_WEEK,
    WEEKLY_BUCKETS,
    WEEKLY_TARGET,
    Predictor,
    backtest,
    blend,
    last_three,
    position_mae,
    relevant,
    report,
    trainable,
)
from statline.model.project import project, project_next_week
from statline.model.schema import projection_problems
from statline.model.status import attach_status
from statline.model.train import (
    WEEKLY_FEATURES,
    WEEKLY_FEATURES_VEGAS,
    WEEKLY_PARAMS,
    quantile_gbm,
)
from statline.server.data import ServerData

FIRST_SEASON = 2015  # earliest data; features start a season later (they need a prior year)
BACKTEST_SEASONS = range(2022, 2026)
WEEKLY_MAX_WEEK = 17
DEFAULT_OUTPUT = Path("data/projections.parquet")
STATUS_ATTEMPTS = 3
STATUS_RETRY_S = 5
DEFAULT_LEAGUE = Path("config/league.yaml")  # the server's default, see scripts/serve.py


def feature_table(
    last_season: int, refresh_last: bool, max_week: int = ROS_MAX_WEEK
) -> pd.DataFrame:
    """Past seasons come from cache; the last one is re-downloaded when it is in progress."""
    past = range(FIRST_SEASON, last_season)
    frames = []
    for load in (load_weekly, load_snaps, load_rosters):
        frames.append(pd.concat([load(past), load([last_season], refresh=refresh_last)]))
    weekly, snaps, rosters = frames
    games = attach_snap_share(weekly, snaps, rosters)
    seasons = range(FIRST_SEASON + 1, last_season + 1)
    schedule = pd.concat(
        [load_schedules(seasons[:-1]), load_schedules([last_season], refresh=refresh_last)]
    )
    return build_features(games, rosters, schedule, seasons=seasons, max_week=max_week)


def run_backtest() -> None:
    table = feature_table(max(BACKTEST_SEASONS), refresh_last=False)
    preds = backtest(table, {**BASELINES, "quantile gbm": quantile_gbm}, BACKTEST_SEASONS)
    print("All players\n")
    print(report(preds).to_markdown())
    print(f"\nAlready-relevant players ({len(relevant(preds)) // (len(BASELINES) + 1)} rows)\n")
    print(report(relevant(preds)).to_markdown())


def run_weekly_backtest() -> None:
    table = feature_table(max(BACKTEST_SEASONS), refresh_last=False, max_week=WEEKLY_MAX_WEEK)

    def ros_gbm(train: pd.DataFrame) -> Predictor:
        """The live ROS model as it would be, trained on the seasons `train` covers."""
        past = (table["season"] <= train["season"].max()) & (table["as_of_week"] <= ROS_MAX_WEEK)
        return quantile_gbm(trainable(table[past]))

    weekly_gbm = partial(quantile_gbm, target=WEEKLY_TARGET, params=WEEKLY_PARAMS)
    methods = {
        "ros gbm p50": ros_gbm,
        "blend": partial(blend, target=WEEKLY_TARGET),
        "last 3": last_three,
        "weekly gbm": partial(weekly_gbm, features=WEEKLY_FEATURES),
        "weekly gbm + vegas": partial(weekly_gbm, features=WEEKLY_FEATURES_VEGAS),
    }
    preds = backtest(table, methods, BACKTEST_SEASONS, target=WEEKLY_TARGET)
    print("Next-week PPR, test seasons 2022-2025.")
    print("ros gbm p10/p90 are rest-of-season intervals, not weekly ones.")
    for title, rows in (("All players", preds), ("Already-relevant players", relevant(preds))):
        print(f"\n{title} ({len(rows) // len(methods)} rows)\n")
        print(report(rows, WEEKLY_TARGET, WEEKLY_BUCKETS).to_markdown())
        print(f"\n{title}: MAE by position\n")
        print(position_mae(rows, WEEKLY_TARGET).to_markdown())


def status_tables(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Display-only inputs: a failed download yields null availability, not a failed build."""
    frames = []
    for name, load in (("roster status", load_roster_status), ("injuries", load_injuries)):
        frames.append(_with_retries(name, lambda load=load: load(season)))
    return frames[0], frames[1]


def _with_retries(name: str, load: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Downloads fail transiently; retry before degrading to an empty frame."""
    for attempt in range(1, STATUS_ATTEMPTS + 1):
        try:
            return load()
        except Exception as error:  # noqa: BLE001 - nflreadpy raises assorted network errors
            print(f"warning: {name} download failed (attempt {attempt}): {error}")
            if attempt < STATUS_ATTEMPTS:
                time.sleep(STATUS_RETRY_S * attempt)
    print(f"warning: no {name}; its fields will be null")
    return pd.DataFrame(columns=["player_id", "week"])


def run_projections(season: int, as_of_week: int, output: Path) -> None:
    table = feature_table(season, refresh_last=True, max_week=max(WEEKLY_MAX_WEEK, as_of_week))
    projections = project(table, season, as_of_week)
    weekly = project_next_week(table, season, as_of_week)
    projections = projections.merge(weekly, on="player_id", how="left", validate="one_to_one")
    roster_status, injuries = status_tables(season)
    projections = attach_status(projections, roster_status, injuries)
    output.parent.mkdir(parents=True, exist_ok=True)
    projections.to_parquet(output, index=False)
    print(f"wrote {len(projections)} projections to {output}\n")
    print(projections.head(15).round(1).to_string(index=False))


def resolve_week(value: str, season: int) -> int:
    """`latest` means the weeks completed so far; anything else is an explicit week."""
    if value == "latest":
        return completed_weeks(load_schedule(season))
    return int(value)


def run_check(path: Path, expected_week: int, season: int | None) -> None:
    """Quality gate for a built file; exits non-zero listing every failure."""
    problems = []
    try:
        ServerData.load(path, DEFAULT_LEAGUE)  # the validation the server runs at startup
        projections = pd.read_parquet(path)
        problems = projection_problems(projections, expected_week, season)
    except (OSError, ValueError, KeyError) as error:
        problems.append(f"server would not load {path}: {error}")
    if problems:
        sys.exit("projection check failed:\n" + "\n".join(f"- {p}" for p in problems))
    print(f"ok: {len(projections)} projections, as_of_week {expected_week}, {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build live projections, or print the backtest table."
    )
    parser.add_argument("--backtest", action="store_true", help="print the backtest table")
    parser.add_argument(
        "--backtest-weekly", action="store_true", help="print the next-week backtest tables"
    )
    parser.add_argument("--season", type=int, help="season to project")
    parser.add_argument(
        "--as-of-week", help="regular-season weeks completed: an integer or `latest`"
    )
    parser.add_argument(
        "--print-week", action="store_true", help="print the weeks completed in --season"
    )
    parser.add_argument("--check", type=Path, help="quality-check a projections parquet")
    parser.add_argument("--expect-week", type=int, help="as_of_week --check must find")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="projections parquet")
    args = parser.parse_args()
    if args.backtest:
        run_backtest()
    elif args.backtest_weekly:
        run_weekly_backtest()
    elif args.check is not None:
        if args.expect_week is None:
            parser.error("--check needs --expect-week")
        run_check(args.check, args.expect_week, args.season)
    elif args.print_week and args.season is not None:
        print(completed_weeks(load_schedule(args.season)))
    elif args.season is not None and args.as_of_week is not None:
        try:
            week = resolve_week(args.as_of_week, args.season)
        except ValueError:
            parser.error("--as-of-week must be an integer or `latest`")
        print(f"as of week {week}")
        run_projections(args.season, week, args.output)
    else:
        parser.error(
            "pass --backtest, --backtest-weekly, --check, --season with --print-week, "
            "or --season with --as-of-week"
        )


if __name__ == "__main__":
    main()
