"""Live projections: train on every completed season, predict one (season, as-of week)."""

from datetime import UTC, datetime
from functools import partial

import pandas as pd

from statline.model.evaluate import ROS_MAX_WEEK, WEEKLY_TARGET, Method, trainable
from statline.model.schema import NEXT_WEEK_COLUMNS, OUTPUT_COLUMNS
from statline.model.train import WEEKLY_FEATURES, WEEKLY_PARAMS, quantile_gbm

weekly_gbm = partial(
    quantile_gbm, target=WEEKLY_TARGET, features=WEEKLY_FEATURES, params=WEEKLY_PARAMS
)


def project(
    table: pd.DataFrame, season: int, as_of_week: int, method: Method = quantile_gbm
) -> pd.DataFrame:
    """Unlike training rows, live rows are not filtered on remaining games: the future is
    unknown, so every player with a row at this week gets a projection.
    Training stops at ROS_MAX_WEEK whatever the live week is."""
    past = (table["season"] < season) & (table["as_of_week"] <= ROS_MAX_WEEK)
    train = trainable(table[past])
    live = table[(table["season"] == season) & (table["as_of_week"] == as_of_week)]
    pred = method(train)(live)
    out = live.join(pred).assign(built_on=datetime.now(UTC).date().isoformat())[OUTPUT_COLUMNS]
    return out.sort_values("p50", ascending=False).reset_index(drop=True)


def project_next_week(
    table: pd.DataFrame, season: int, as_of_week: int, method: Method = weekly_gbm
) -> pd.DataFrame:
    """player_id plus NEXT_WEEK_COLUMNS for every live row. A bye has no quantiles; once no
    live player has a game left, every weekly column is null."""
    live = table[(table["season"] == season) & (table["as_of_week"] == as_of_week)]
    playing = live[~live["next_bye"]]
    out = pd.DataFrame(index=live.index, columns=NEXT_WEEK_COLUMNS, dtype=object)
    if len(playing):
        train = trainable(table[table["season"] < season], WEEKLY_TARGET)
        pred = method(train)(playing)
        out["next_week"] = live["next_week"]
        out["next_bye"] = live["next_bye"]
        out.loc[playing.index, "next_opponent"] = playing["next_opponent"]
        out.loc[playing.index, "next_home"] = playing["next_home"] == 1
        for q in ("p10", "p50", "p90"):
            out.loc[playing.index, f"next_{q}"] = pred[q]
    out = out.astype(
        {
            "next_week": "Int64",
            "next_home": "boolean",
            "next_bye": "boolean",
            "next_p10": "Float64",
            "next_p50": "Float64",
            "next_p90": "Float64",
        }
    )
    out["next_opponent"] = out["next_opponent"].where(out["next_opponent"].notna(), None)
    out.insert(0, "player_id", live["player_id"])
    return out.reset_index(drop=True)
