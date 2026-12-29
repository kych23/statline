import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from statline.model.evaluate import Predictor
from statline.model.project import project
from statline.model.schema import OUTPUT_COLUMNS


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
    monkeypatch.setattr(build, "project", lambda table, season, week: table)
    monkeypatch.setattr(build, "status_tables", lambda season: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(build, "attach_status", lambda projections, roster, injuries: projections)
    build.run_projections(2026, 16, tmp_path / "out.parquet")
    assert requested == [16]
