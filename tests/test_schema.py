import pandas as pd
import pytest

from statline.model.schema import (
    FINAL_WEEK,
    MIN_NEXT_WEEK_PLAYERS,
    MIN_PLAYERS,
    NEXT_WEEK_COLUMNS,
    OUTPUT_COLUMNS,
    projection_problems,
)


def projections(rows: int = MIN_PLAYERS, week: int = 9, season: int = 2026) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "player_id": [f"00-{i}" for i in range(rows)],
            "season": season,
            "name": "A",
            "position": "WR",
            "team": "DET",
            "as_of_week": week,
            "p10": 4.0,
            "p50": 8.0,
            "p90": 14.0,
            "built_on": "2026-11-10",
        }
    )
    assert list(df.columns) == OUTPUT_COLUMNS
    playing = week < FINAL_WEEK
    weekly = {
        "next_week": week + 1 if playing else None,
        "next_opponent": "GB" if playing else None,
        "next_home": True if playing else None,
        "next_bye": False if playing else None,
        "next_p10": 3.0 if playing else None,
        "next_p50": 8.0 if playing else None,
        "next_p90": 16.0 if playing else None,
    }
    assert list(weekly) == NEXT_WEEK_COLUMNS
    return df.assign(**weekly)


def test_good_frame_has_no_problems() -> None:
    assert projection_problems(projections(), 9, season=2026) == []


def test_season_is_optional() -> None:
    assert projection_problems(projections(season=1999), 9) == []


def test_too_few_rows() -> None:
    problems = projection_problems(projections(rows=MIN_PLAYERS - 1), 9)
    assert len(problems) == 1 and "rows" in problems[0]


def test_null_quantile() -> None:
    df = projections()
    df.loc[0, "p50"] = None
    problems = projection_problems(df, 9)
    assert problems == ["1 null values in p50"]


def test_crossed_quantiles() -> None:
    df = projections()
    df.loc[0, "p10"] = 9.0
    df.loc[1, "p90"] = 7.0
    assert projection_problems(df, 9) == ["2 rows violate p10 <= p50 <= p90"]


def test_wrong_week() -> None:
    assert "as_of_week" in projection_problems(projections(week=8), 9)[0]


def test_mixed_weeks() -> None:
    df = projections()
    df.loc[0, "as_of_week"] = 8
    assert "as_of_week" in projection_problems(df, 9)[0]


def test_wrong_season() -> None:
    problems = projection_problems(projections(season=2025), 9, season=2026)
    assert len(problems) == 1 and "season" in problems[0]


def test_reports_every_failure() -> None:
    df = projections(rows=MIN_PLAYERS - 1, week=8)
    df.loc[0, "p50"] = None
    assert len(projection_problems(df, 9)) == 4


@pytest.mark.parametrize("week", [0, 18])
def test_week_bounds_are_not_special(week: int) -> None:
    assert projection_problems(projections(week=week), week) == []


def test_missing_weekly_columns_are_one_problem() -> None:
    df = projections().drop(columns=["next_week", "next_p50"])
    assert projection_problems(df, 9) == ["missing weekly columns ['next_week', 'next_p50']"]
    assert len(projection_problems(projections(week=18).drop(columns="next_bye"), 18)) == 1


@pytest.mark.parametrize("value", [9, None])
def test_wrong_next_week(value: int | None) -> None:
    df = projections()
    df.loc[0, "next_week"] = value
    assert projection_problems(df, 9) == ["1 rows have next_week other than 10"]


def test_null_weekly_quantile_allowed_only_on_bye() -> None:
    df = projections()
    df.loc[[0, 1], "next_p50"] = None
    df.loc[0, "next_bye"] = True
    assert projection_problems(df, 9) == ["1 non-bye rows have null next_p50"]


def test_crossed_weekly_quantiles() -> None:
    df = projections()
    df.loc[0, "next_p10"] = 9.0
    df.loc[1, "next_p90"] = 7.0
    assert projection_problems(df, 9) == ["2 rows violate next_p10 <= next_p50 <= next_p90"]


def test_too_few_weekly_projections() -> None:
    df = projections()
    byes = len(df) - MIN_NEXT_WEEK_PLAYERS + 1
    df.loc[: byes - 1, "next_bye"] = True
    df.loc[: byes - 1, ["next_p10", "next_p50", "next_p90"]] = None
    assert projection_problems(df, 9) == ["only 199 weekly projections, expected at least 200"]
