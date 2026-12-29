"""Projection tools: plain functions over ServerData, plus their MCP registration."""

import math
import secrets
from typing import Annotated, Any, Literal

import anyio.to_thread
import pandas as pd
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_access_token
from pydantic import Field

from statline.draft.league import League
from statline.draft.mock import mock_draft as run_mock_draft
from statline.server.data import ServerData
from statline.server.limits import Busy, HeavyToolGate, OverQuota, quota_caller
from statline.server.resolve import resolve

Position = Literal["QB", "RB", "WR", "TE"]
SortBy = Literal["vor", "p50"]
MAX_NAMES = 8
# Both come from the README backtest MAE table.
CLOSE_CALL_PPG = 1.5
TYPICAL_ERROR_PPG = (2.5, 3.3)
WEEKLY_STATUS_NOTE = (
    "availability and injury come from the weekly build (status_as_of_week) and can lag "
    "game-day news; check before recommending a player and name a pivot for Questionable "
    "or Doubtful players."
)
WEEKLY_NOTE = (
    "weekly is the projection for that one week, assuming he plays: weekly p10 and p90 are a "
    "realistic floor and ceiling, and about 8 in 10 scores land between them. Use weekly for "
    "start/sit, and projection for trades and waivers. Weekly p50 gaps under 3 points are close "
    "calls: the higher player wins only 52-60% of the time. Do not credit a weekly number to "
    "the matchup, which barely moves it, and do not add up p50s to estimate a team total, which "
    "would run low. weekly is null when unavailable."
)
STARTER_SLOTS = ("QB", "RB", "WR", "TE", "FLEX")
MAX_TOP_N = 50
MAX_SEED = 2**31 - 1
BUSY_RETRY_AFTER_S = 15


def _starters_text(league: League) -> str:
    parts = [f"{league.slots[s]} {s}" for s in STARTER_SLOTS if league.slots.get(s, 0) > 0]
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def analyst_notes(league: League) -> list[str]:
    """Prescriptive guidance for the model, carried in outputs because claude.ai does not
    show it the server instructions."""
    low, high = TYPICAL_ERROR_PPG
    return [
        "projection p10-p90 is an 80% range for the player's rest-of-season AVERAGE PPR points "
        "per game, not a weekly floor or ceiling. Never call p10 a worst case or floor, or p90 a "
        "ceiling or boom week; single games swing far more.",
        f"projection p50 gaps under {CLOSE_CALL_PPG} points per game are within typical error "
        f"({low}-{high}): call them a close call and break the tie on role, health, bye or "
        "schedule, not the decimal.",
        f"vor assumes a {league.teams}-team league starting {_starters_text(league)}; "
        "in other formats lean on p50.",
        "Call a tool before quoting any number; never invent projections or cite average "
        "draft position.",
    ]


def bad_request(message: str) -> dict[str, Any]:
    return {"error": "bad_request", "message": message}


def status_fields(row: Any) -> dict[str, str | None]:
    """availability/injury for a projections row; null when unknown or the file predates them."""
    return {
        key: value if isinstance(value := row.get(key), str) else None
        for key in ("availability", "injury")
    }


def weekly_fields(row: Any) -> dict[str, Any] | None:
    """The coming week for a projections row; None when the file has no weekly numbers."""
    if row is None or pd.isna(week := row.get("next_week")):
        return None
    if row["next_bye"]:
        return {"week": int(week), "bye": True}
    side = "vs" if row["next_home"] else "at"
    return {
        "week": int(week),
        "matchup": f"{side} {row['next_opponent']}",
        **{q: round(float(row[f"next_{q}"]), 1) for q in ("p10", "p50", "p90")},
    }


def as_of(data: ServerData) -> dict[str, Any]:
    return {"season": data.season, "week": data.as_of_week, "data_date": data.data_date}


def get_player(data: ServerData, names: list[str]) -> dict[str, Any]:
    if not 1 <= len(names) <= MAX_NAMES:
        return bad_request(f"pass between 1 and {MAX_NAMES} names")
    table = data.projections
    position_rank = table.groupby("position")["p50"].rank(ascending=False, method="min")

    players: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for query in names:
        res = resolve(query, table)
        if res.status == "resolved" and res.player_index is not None:
            row: Any = table.loc[res.player_index]
            players.append(
                {
                    "name": row["name"],
                    "position": row["position"],
                    "team": row["team"],
                    **status_fields(row),
                    "projection": {k: round(float(row[k]), 1) for k in ("p10", "p50", "p90")},
                    "weekly": weekly_fields(row),
                    "vor": round(float(row["vor"]), 1),
                    "position_rank": int(position_rank[res.player_index]),
                }
            )
        elif res.status == "ambiguous":
            ambiguous.append(
                {
                    "query": query,
                    "candidates": [
                        {k: table.loc[i, k] for k in ("name", "position", "team")}
                        for i in res.candidates
                    ],
                }
            )
        else:
            unresolved.append(query)

    result: dict[str, Any] = {
        "players": players,
        "ambiguous": ambiguous,
        "unresolved": unresolved,
        "as_of": as_of(data),
        "status_as_of_week": data.status_as_of,
        "analyst_notes": [*analyst_notes(data.league), WEEKLY_STATUS_NOTE],
    }
    if any(p["weekly"] for p in players):
        result["analyst_notes"].append(WEEKLY_NOTE)
    if len(players) >= 2:
        ordered = sorted(players, key=lambda p: p["projection"]["p50"], reverse=True)
        best = ordered[0]["projection"]["p50"]
        result["comparison"] = [
            {
                "name": p["name"],
                "p50": p["projection"]["p50"],
                "delta_p50": round(p["projection"]["p50"] - best, 1),
                "weekly_p50": (p["weekly"] or {}).get("p50"),
            }
            for p in ordered
        ]
    return result


def rankings(
    data: ServerData,
    position: Position | None = None,
    top_n: int = 20,
    sort_by: SortBy = "vor",
) -> dict[str, Any]:
    if not 1 <= top_n <= MAX_TOP_N:
        return bad_request(f"top_n must be between 1 and {MAX_TOP_N}")
    table = data.projections
    if position is not None:
        table = table[table["position"] == position]
    top = table.sort_values(sort_by, ascending=False).head(top_n)
    rows = [
        {
            "rank": rank,
            "name": row["name"],
            "position": row["position"],
            "team": row["team"],
            **status_fields(row),
            **{k: round(float(row[k]), 1) for k in ("p10", "p50", "p90", "vor")},
        }
        for rank, (_, row) in enumerate(top.iterrows(), start=1)
    ]
    return {
        "rankings": rows,
        "position": position,
        "sort_by": sort_by,
        "as_of": as_of(data),
        "status_as_of_week": data.status_as_of,
        "analyst_notes": [*analyst_notes(data.league), WEEKLY_STATUS_NOTE],
    }


def _round1(value: Any) -> float | None:
    return None if math.isnan(value) else round(float(value), 1)


async def mock_draft(
    data: ServerData, gate: HeavyToolGate, caller: str, seat: int, seed: int | None
) -> dict[str, Any]:
    board = data.board
    if board is None:
        return {"error": "unavailable", "message": "mock drafts are not configured on this server"}
    league = data.league
    if not 1 <= seat <= league.teams:
        return bad_request(f"seat must be between 1 and {league.teams}")
    if seed is None:
        seed = secrets.randbelow(2**31)
    elif not 0 <= seed <= MAX_SEED:
        return bad_request(f"seed must be between 0 and {MAX_SEED}")

    try:
        async with gate.slot(caller):
            result = await anyio.to_thread.run_sync(run_mock_draft, board, league, seat, seed)
    except Busy:
        return {"status": "busy", "retry_after_s": BUSY_RETRY_AFTER_S}
    except OverQuota as exc:
        return {"status": "rate_limited", "resets_in_s": exc.resets_in_s}

    mine = result.picks[result.picks["team"] == seat]
    roster = [
        {
            "round": int(pick["round"]),
            "pick": int(pick["pick_no"]),
            "name": pick["name"],
            "position": pick["position"],
            "p50": _round1(board["p50"].iloc[pick["player"]]),
            "vor": _round1(pick["vor"]),
        }
        for _, pick in mine.iterrows()
    ]
    return {
        "seat": seat,
        "seed": seed,
        "league": {"teams": league.teams, "rounds": league.rounds},
        "roster": roster,
        "note": ("Roster p50 and vor are preseason (week 0) PPR points per game."),
        "method": (
            "Opponents draft by average draft position with calibrated randomness; "
            "your picks maximize starting-lineup value over replacement."
        ),
    }


def register(server: FastMCP, data: ServerData, gate: HeavyToolGate) -> None:
    read_only = {"read_only_hint": True}

    @server.tool(name="get_player", title="Get player projections", annotations=read_only)
    def get_player_tool(
        names: Annotated[
            list[str],
            Field(description="1-8 player names; suffixes, last names and typos are tolerated"),
        ],
    ) -> dict[str, Any]:
        """Projected rest-of-season average PPR points per game for named players
        (`projection`): p50 is the median, p10-p90 an 80% range for that season-long average
        (`projection` numbers are not single-week scores). Each player also carries `weekly`,
        the coming week's projection with a real p10/p90 floor and ceiling, opponent and bye
        (null if unavailable); use it for start/sit. Also value over replacement and position
        rank, and availability (roster status) and injury report. Availability/injury come from
        nflverse as of the projection build (refreshed weekly, may lag game-day news; league
        tools carry Yahoo's live status). Two or more players also get a comparison against the
        best one. Follow the analyst_notes in the response when answering."""
        return get_player(data, names)

    @server.tool(name="rankings", title="Player rankings", annotations=read_only)
    def rankings_tool(
        position: Annotated[
            Position | None, Field(description="Restrict to one position; omit for all")
        ] = None,
        top_n: Annotated[int, Field(description="Number of players, 1-50", ge=1, le=50)] = 20,
        sort_by: Annotated[
            SortBy,
            Field(description="vor: value over replacement (cross-position); p50: median points"),
        ] = "vor",
    ) -> dict[str, Any]:
        """Top players by projected rest-of-season average PPR points per game (p10-p90 is an
        80% range for that average, not single-week scores), ranked by value over replacement
        or median projection. Each player carries availability and injury (from nflverse as of
        the build, refreshed weekly, may lag game-day news; league tools carry Yahoo's live
        status). Follow the analyst_notes in the response when answering."""
        return rankings(data, position, top_n, sort_by)

    @server.tool(name="mock_draft", title="Mock draft", annotations=read_only)
    async def mock_draft_tool(
        seat: Annotated[int, Field(description="Your draft position, 1 to the number of teams")],
        seed: Annotated[
            int | None,
            Field(description="Replay a previous draft by its seed; omit for a new draft"),
        ] = None,
    ) -> dict[str, Any]:
        """Simulate a full snake mock draft and return the roster picked from your seat.
        Opponents pick by average draft position with noise; your picks follow projected
        value. Limited per hour: per Yahoo account when signed in, shared otherwise."""
        token = get_access_token()
        caller = quota_caller(token.subject if token is not None else None)
        return await mock_draft(data, gate, caller, seat, seed)
