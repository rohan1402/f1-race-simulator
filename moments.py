"""Answers the questions the app's screens ask: what a race looked like, what happens
if a driver pits at other times, and which lap would have been best.

No Streamlit here, so everything can be tested on its own. All answers are plain
JSON values. Tyres are single letters: S, M, H, I, W, or ? when the data is missing.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import replay3d
from commentary import SURNAME
from simulator.engine import list_races, load_race
from simulator.playable import SC_PIT_FACTOR, STAY, PlayableRace, RaceContext

NAMES = {"S": "SOFT", "M": "MEDIUM", "H": "HARD", "I": "INTER", "W": "WET"}
LETTER = {v: k for k, v in NAMES.items()}
PLACE = {
    "2022 Brazilian Grand Prix": "São Paulo 2022",
    "2021 Abu Dhabi Grand Prix": "Abu Dhabi 2021",
    "2023 Las Vegas Grand Prix": "Las Vegas 2023",
    "2023 Italian Grand Prix":   "Monza 2023",
    "2022 Monaco Grand Prix":    "Monaco 2022",
    "2019 German Grand Prix":    "Hockenheim 2019",
}
# The front page: dry races only, because the engine is weaker on a drying track.
FAMOUS = [
    ("2022 Brazilian Grand Prix", "PER", 53, "Everyone slows down. Do you pit?"),
    ("2021 Abu Dhabi Grand Prix", "HAM", 53, "Six laps from the title. Do you pit?"),
    ("2023 Las Vegas Grand Prix", "LEC", 27, "Nearly new tyres. Do you pit?"),
    ("2023 Italian Grand Prix",   "SAI", 17, "You just lost the lead. Do you pit?"),
]
SHORTEST = 8       # drivers who did fewer laps than this are not offered
GRID_LAPS = 14     # laps compared in "was there a better lap to pit?"


def _name(code: str) -> str:
    return SURNAME.get(code, code)


def _letter(compound) -> str:
    return LETTER.get(str(compound), "?")


@lru_cache(maxsize=None)
def context(race: str) -> RaceContext:
    return RaceContext(load_race(race))


@lru_cache(maxsize=None)
def _real_stops(race: str, driver: str) -> dict[int, str]:
    """Lap of each real stop and the tyre fitted, named as in the data. Driving into
    the pits to retire is not a stop."""
    ctx = context(race)
    helper = PlayableRace(ctx.df, driver, 2, ctx)
    return {L: str(helper._row(driver, L + 1).Compound)
            for (d, L), r in sorted(ctx.rows.items(), key=lambda x: x[0][1])
            if d == driver and r.PitInLap and 2 <= L < ctx.last_lap[driver]}


def _around(race: PlayableRace) -> list[list]:
    """The five cars around you: place, name, gap to you in seconds, tyre, tyre age."""
    order = sorted(race.t, key=race.t.get)
    i = order.index(race.driver)
    lo = max(0, min(i - 2, len(order) - 5))
    out = []
    for pos, d in enumerate(order[lo:lo + 5], lo + 1):
        r = race._row(d, race.lap)
        mine = d == race.driver
        out.append([pos, _name(d), 0 if mine else round(race.t[d] - race.t[race.driver], 1),
                    _letter(race.compound if mine else r.Compound),
                    int(race.age if mine else r.TyreLife)])
    return out


def _snapshot(race: PlayableRace) -> dict:
    """What you know just before you decide the coming lap."""
    order = sorted(race.t, key=race.t.get)
    return {"pos": order.index(race.driver) + 1, "tyre": _letter(race.compound),
            "age": int(race.age), "order": _around(race)}


def _stints(rows) -> list[list]:
    """First lap, last lap, tyre, and laps on that set at the end of the stint."""
    out, boxed = [], False
    for r in rows.sort_values("LapNumber").drop_duplicates("LapNumber").itertuples():
        lap, tyre = int(r.LapNumber), _letter(r.Compound)
        if not out or boxed or tyre != out[-1][2]:
            out.append([lap, lap, tyre, 0])
        out[-1][1], out[-1][3] = lap, int(r.TyreLife)
        boxed = bool(r.PitInLap)
    return out


@lru_cache(maxsize=None)
def _longest(race: str) -> dict[str, tuple[int, str]]:
    """The most laps anyone did on one set of each tyre, and who."""
    df = context(race).df
    out = {}
    for compound, rows in df.groupby("Compound"):
        top = rows.loc[rows.TyreLife.idxmax()]
        out[_letter(compound)] = (int(top.TyreLife), _name(top.Driver))
    return out


@lru_cache(maxsize=None)
def drivers(race: str) -> list[list[str]]:
    """Code and name, in finishing order. Drivers who stopped very early are left out."""
    ctx = context(race)
    last = ctx.df.sort_values("LapNumber").groupby("Driver").last()
    last["done"] = [ctx.finished(d) for d in last.index]
    order = last.sort_values(["done", "LapNumber", "Position"], ascending=[False, False, True])
    order = [*order[order.done].sort_values("Position").index, *order[~order.done].index]
    return [[d, _name(d)] for d in order if ctx.last_lap[d] >= SHORTEST]


@lru_cache(maxsize=None)
def race_info(race: str, driver: str) -> dict:
    """Everything about the real race that does not depend on your decisions."""
    ctx, df = context(race), context(race).df
    mine = df[df.Driver == driver].sort_values("LapNumber").drop_duplicates("LapNumber")
    last, finished = int(ctx.last_lap[driver]), bool(ctx.finished(driver))
    pos = mine.set_index("LapNumber").Position
    full = ctx.pit_in + ctx.pit_out

    around = {}
    history = PlayableRace(df, driver, 2, ctx)
    while not history.finished and history.lap < last:
        around[history.lap + 1] = _around(history)
        history.step(history.history_action())

    ends = df.sort_values("LapNumber").groupby("Driver").last()
    return {
        "race": race, "place": PLACE[race], "driver": driver, "name": _name(driver),
        "n": int(ctx.n), "last": last, "out": None if finished else last,
        "drivers": drivers(race),
        "status": [0] + [int(ctx.status[L]) for L in range(1, ctx.n + 1)],
        "stints": _stints(mine),
        "stops": [[L, _letter(c)] for L, c in _real_stops(race, driver).items()],
        "pos": [0] + [int(pos[L]) if L in pos.index and np.isfinite(pos[L]) else 0
                      for L in range(1, ctx.n + 1)],
        "fin": int(pos.iloc[-1]),
        "gap": round(float(mine.GapToLeader.iloc[-1]), 1) if last == ctx.n else None,
        "order": sorted([int(r.Position), _name(d)] for d, r in ends.iterrows() if ctx.finished(d)),
        "around": around,
        "options": [""] + ["".join(_letter(c) for c in ctx.compounds_at(L)) if L < ctx.n - 1 else ""
                           for L in range(1, ctx.n + 1)],
        "cost": round(float(full), 1), "slowcost": round(float(full * SC_PIT_FACTOR), 1),
        "wet": bool(df.Compound.isin(["INTER", "WET"]).any()),
    }


def _play(race: str, driver: str, start: int, plan: dict[int, str], asks: dict | None = None,
          changed: bool = False) -> PlayableRace:
    """Run to the flag. Laps before `start` are the real ones."""
    ctx = context(race)
    game = PlayableRace(ctx.df, driver, start, ctx)
    game.diverged = changed
    while not game.finished:
        if asks is not None:
            asks[game.lap + 1] = _snapshot(game)
        game.step(plan.get(game.lap + 1, STAY))
    return game


def _named(race: str, driver: str, plan) -> dict[int, str]:
    """Turn [[lap, letter], ...] into the engine's {lap: compound}."""
    real = _real_stops(race, driver)
    out = {}
    for lap, tyre in plan:
        if tyre not in NAMES and int(lap) not in real:
            raise ValueError(f"No tyre was chosen for the stop on lap {lap}.")
        out[int(lap)] = NAMES.get(tyre) or real[int(lap)]
    return out


def _finish(game: PlayableRace) -> int:
    return 1 + int(sum(t < game.t[game.driver] for t in game.t.values()))


@lru_cache(maxsize=256)
def _control(race: str, driver: str, start: int) -> int:
    """Where the engine puts this driver with the real team's stops. Comparing this
    with the real result shows how far to trust it."""
    real = {L: c for L, c in _real_stops(race, driver).items() if L >= start}
    return _finish(_play(race, driver, start, real, changed=True))


@lru_cache(maxsize=128)
def _run(race: str, driver: str, start: int, plan: tuple) -> dict:
    ctx, asks = context(race), {}
    game = _play(race, driver, start, _named(race, driver, plan), asks)
    counter = game.result()[1]
    mine = counter[counter.Driver == driver].sort_values("LapNumber").drop_duplicates("LapNumber")
    pos = mine.set_index("LapNumber").Position
    first = max(1, start - replay3d.LEAD_IN)
    order = sorted(game.t, key=game.t.get)        # everyone at the flag, lapped cars too
    stints, longest = _stints(mine), _longest(race)

    # Your new tyres against the longest anyone really ran that type. A set asked to do
    # more than anyone managed matters most, whether or not it is new.
    tested = [s for s in stints if s[1] >= start and s[2] in NAMES]
    ask_of = lambda s: s[3] / longest.get(s[2], (0.1, ""))[0]
    worst = max(tested, key=lambda s: (ask_of(s) > 1, s[0] >= start, ask_of(s)), default=None)
    payload = replay3d.build_payload(ctx, counter, driver, start, race)
    return {
        "replay": payload, "why": payload["why"][:-1], "start": start, "plan": [list(p) for p in plan],
        "fin": _finish(game), "gap": round(float(game.t[driver] - game.t[order[0]]), 1),
        "first": first, "pos": [int(pos.get(L, 0)) for L in range(first, ctx.n + 1)],
        "order": [[pos, _name(d)] for pos, d in enumerate(order, 1)],
        "same": not game.diverged, "dsq": bool(game.broke_tyre_rule),
        "stints": stints, "asks": asks, "control": _control(race, driver, start),
        "test": worst and [worst[2], worst[3], *longest.get(worst[2], (0, ""))],
    }


def run(race: str, driver: str, start: int, plan) -> dict:
    """Your race with these stops from lap `start`, ready to replay."""
    plan = tuple(sorted((int(L), str(t)) for L, t in plan))
    return _run(race, driver, max(2, int(start)), plan)


@lru_cache(maxsize=64)
def _grid(race: str, driver: str, start: int, plan: tuple) -> dict:
    ctx = context(race)
    lap, later = (plan[0][0], plan[1:]) if plan else (start, ())
    before = [L for L in _real_stops(race, driver) if L < start]
    lo = min(lap, max(2, lap - 6, max(before, default=-1) + 3))
    hi = max(lap, min(lo + GRID_LAPS - 1, ctx.n - 2, ctx.last_lap[driver] + 1,
                      *(L - 3 for L, _ in later)))
    others, fin = _named(race, driver, later), {}
    out = PlayableRace(ctx.df, driver, start, ctx)       # staying out, one lap at a time
    for L in range(lo, hi + 1):
        while out.lap < L - 1:
            out.step(STAY)
        for c in ctx.compounds_at(L):
            game = out.fork() if L >= start else PlayableRace(ctx.df, driver, L, ctx)
            while not game.finished:
                game.step({L: c, **others}.get(game.lap + 1, STAY))
            fin[f"{L}{_letter(c)}"] = -1 if game.broke_tyre_rule else _finish(game)
    return {"laps": list(range(lo, hi + 1)), "fin": fin, "later": [list(p) for p in later]}


def grid(race: str, driver: str, start: int, plan) -> dict:
    """Finishing place for each lap and tyre of your first stop, the rest unchanged.
    A place of -1 means disqualified for using only one type of tyre."""
    return _grid(race, driver, max(2, int(start)),
                 tuple(sorted((int(L), str(t)) for L, t in plan)))


def boot() -> dict:
    """What the front page needs before anyone has clicked."""
    famous = [{"race": r, "driver": d, "start": L, "question": q, "place": PLACE[r],
               "name": _name(d), "track": replay3d.track_points(r)[::4]}
              for r, d, L, q in FAMOUS]
    order = [r for r, *_ in FAMOUS]
    order += [r for r in list_races() if r not in order]
    return {"famous": famous, "races": [[r, PLACE[r]] for r in order]}


def answer(want: dict) -> dict:
    """One request from the page. Problems come back as text, never as a crash."""
    try:
        race, driver = want["race"], want["driver"] or drivers(want["race"])[0][0]
        kind = want["kind"]
        if kind == "race":
            value = race_info(race, driver)
        elif kind == "run":
            value = run(race, driver, want["start"], want["plan"])
        elif kind == "grid":
            value = grid(race, driver, want["start"], want["plan"])
        else:
            raise ValueError(f"Unknown request: {kind}")
        return {"id": want["id"], "value": value}
    except (ValueError, KeyError) as err:
        text = str(err) if isinstance(err, ValueError) else "That race or driver is not in the data."
        return {"id": want.get("id"), "error": text}
