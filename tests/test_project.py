import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from statline.model.evaluate import Predictor
from statline.model.project import project, project_next_week
from statline.model.schema import NEXT_WEEK_COLUMNS, OUTPUT_COLUMNS


def mean_method(train: pd.DataFrame) -> Predictor:
    """Stub model: predicts the training mean, so the test is about row selection."""
    mean = train["ros_ppg"].mean()
    return lambda test: pd.DataFrame(
        {"p10": mean - 1, "p50": mean, "p90": mean + 1}, index=test.index
    )


def test_project_trains_on_past_seasons_and_keeps_players_with_unknown_futures() -> None:
    table = pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d", "e"],
            "name": list("ABCDE"),
            "position": ["WR"] * 5,
            "team": ["DET"] * 5,
            "season": [2024, 2024, 2025, 2026, 2026],
            "as_of_week": [9, 9, 9, 9, 8],
            "ros_ppg": [10.0, 99.0, 20.0, float("nan"), float("nan")],
            "ros_games": [5, 1, 5, 0, 0],  # b is untrainable (1 game left)
        }
    )
    out = project(table, season=2026, as_of_week=9, method=mean_method)
    assert out["player_id"].tolist() == ["d"]  # live row kept despite ros_games == 0
    assert out.loc[0, "p50"] == 15.0  # mean of a and c only: b excluded, 2026 excluded
    assert list(out.columns) == OUTPUT_COLUMNS
    assert out.loc[0, "season"] == 2026
    assert out.loc[0, "built_on"] == datetime.now(UTC).date().isoformat()


def late_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d", "e"],
            "name": list("ABCDE"),
            "position": ["WR"] * 5,
            "team": ["DET"] * 5,
            "season": [2025, 2025, 2025, 2026, 2026],
            "as_of_week": [14, 15, 16, 16, 16],
            "ros_ppg": [10.0, 99.0, 99.0, float("nan"), float("nan")],
            "ros_games": [3, 3, 2, 0, 0],
        }
    )


def test_project_projects_every_live_player_after_week_14() -> None:
    out = project(late_table(), season=2026, as_of_week=16, method=mean_method)
    assert sorted(out["player_id"]) == ["d", "e"]
    assert out["p50"].notna().all()


def test_project_never_trains_on_weeks_after_14() -> None:
    seen: list[pd.DataFrame] = []

    def recording_method(train: pd.DataFrame) -> Predictor:
        seen.append(train)
        return mean_method(train)

    project(late_table(), season=2026, as_of_week=16, method=recording_method)
    assert seen[0]["player_id"].tolist() == ["a"]


def test_run_projections_builds_a_table_reaching_the_live_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "build.py"
    spec = importlib.util.spec_from_file_location("build_script", path)
    assert spec and spec.loader
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    requested: list[int] = []

    def fake_feature_table(
        last_season: int, refresh_last: bool, max_week: int = 14
    ) -> pd.DataFrame:
        requested.append(max_week)
        return late_table()

    monkeypatch.setattr(build, "feature_table", fake_feature_table)
    monkeypatch.setattr(build, "project", lambda table, season, week: table.iloc[::-1])
    monkeypatch.setattr(
        build,
        "project_next_week",
        lambda table, season, week: table[["player_id"]].assign(next_week=week + 1),
    )
    monkeypatch.setattr(build, "status_tables", lambda season: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(build, "attach_status", lambda projections, roster, injuries: projections)
    build.run_projections(2026, 16, tmp_path / "out.parquet")
    build.run_projections(2026, 18, tmp_path / "late.parquet")
    assert requested == [17, 18]
    written = pd.read_parquet(tmp_path / "out.parquet")
    assert written["player_id"].tolist() == ["e", "d", "c", "b", "a"]
    assert written["next_week"].tolist() == [17] * 5


def weekly_table() -> pd.DataFrame:
    """a, b: past seasons; c plays at home, d away, e is on bye; f is a later season."""
    return pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d", "e", "f"],
            "season": [2024, 2025, 2026, 2026, 2026, 2027],
            "as_of_week": [16, 17, 9, 9, 9, 9],
            "next_week": [17, 18, 10, 10, 10, 10],
            "next_ppr": [10.0, 20.0, float("nan"), float("nan"), float("nan"), 99.0],
            "next_bye": [False, False, False, False, True, False],
            "next_opponent": ["GB", "GB", "NO", "DET", None, "GB"],
            "next_home": [1.0, 0.0, 1.0, 0.0, float("nan"), 1.0],
        }
    )


def next_mean(seen: list[pd.DataFrame]):
    def method(train: pd.DataFrame) -> Predictor:
        seen.append(train)
        mean = train["next_ppr"].mean()
        return lambda test: pd.DataFrame(
            {"p10": mean - 1, "p50": mean, "p90": mean + 1}, index=test.index
        )

    return method


def test_project_next_week_trains_on_past_seasons_and_marks_byes(tmp_path: Path) -> None:
    seen: list[pd.DataFrame] = []
    out = project_next_week(weekly_table(), 2026, 9, method=next_mean(seen))
    assert seen[0]["player_id"].tolist() == ["a", "b"]  # weeks after 14 are kept
    assert list(out.columns) == ["player_id", *NEXT_WEEK_COLUMNS]
    out.to_parquet(tmp_path / "w.parquet", index=False)
    written = pd.read_parquet(tmp_path / "w.parquet")
    rows = written.set_index("player_id")
    assert written["player_id"].tolist() == ["c", "d", "e"]
    assert rows["next_week"].tolist() == [10, 10, 10]
    assert rows["next_bye"].tolist() == [False, False, True]
    assert written["next_opponent"].tolist()[:2] == ["NO", "DET"]
    assert written["next_home"].tolist()[:2] == [True, False]
    assert written["next_p50"].tolist()[:2] == [15.0, 15.0]
    empty = ["next_opponent", "next_home", "next_p10", "next_p50", "next_p90"]
    assert written[empty].iloc[2].isna().all()


def test_project_next_week_is_all_null_after_the_season(tmp_path: Path) -> None:
    table = weekly_table().assign(next_bye=True)

    def never(train: pd.DataFrame) -> Predictor:
        raise AssertionError("no game left, so no model")

    out = project_next_week(table, 2026, 9, method=never)
    out.to_parquet(tmp_path / "w.parquet", index=False)
    rows = pd.read_parquet(tmp_path / "w.parquet")
    assert rows["player_id"].tolist() == ["c", "d", "e"]
    assert rows[NEXT_WEEK_COLUMNS].isna().all().all()
