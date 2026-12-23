"""3D race replay: your what-if race, with the real race shown as a ghost car.

The page itself is assets/replay3d.html, with a bundled copy of three.js so it works
offline. The app loads it once and hands it the race data as you make decisions.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from commentary import SURNAME, explain
from simulator.playable import RaceContext

ROOT = Path(__file__).parent
TRACK_KEY = {
    "2021 Abu Dhabi Grand Prix": "2021_Abu_Dhabi",
    "2022 Monaco Grand Prix":    "2022_Monaco",
    "2023 Italian Grand Prix":   "2023_Monza",
    "2019 German Grand Prix":    "2019_Hockenheim",
    "2023 Las Vegas Grand Prix": "2023_Las_Vegas",
    "2022 Brazilian Grand Prix": "2022_Brazil",
}
LEAD_IN = 2      # laps shown before your first decision


@lru_cache(maxsize=1)
def page() -> str:
    """The replay page, without any race in it."""
    html = (ROOT / "assets" / "replay3d.html").read_text(encoding="utf-8")
    three = (ROOT / "assets" / "three.min.js").read_text(encoding="utf-8")
    return html.replace("/*THREE*/", three)


@lru_cache(maxsize=None)
def track_points(race_key: str) -> list[list[float]]:
    """The circuit from telemetry. Y points up, so the page flips it before drawing."""
    path = ROOT / "data" / "tracks" / f"{TRACK_KEY[race_key]}.json"
    track = json.loads(path.read_text())
    return [[round((p["x"] - .5) * track["aspect"], 4), round(p["y"] - .5, 4)]
            for p in track["points"]]


def _car(rows: pd.DataFrame, clock: list[float], first: int) -> dict:
    """One car: elapsed time, tyre, position and stops for each lap from `first`."""
    rows = rows.drop_duplicates("LapNumber").set_index("LapNumber")
    laps = range(first, first + len(clock))
    pos = rows.Position.reindex(laps).ffill().bfill()
    return {
        "c": clock,
        "t": "".join(str(rows.Compound.get(L, "?"))[0] for L in laps),
        "p": [L for L in laps if L in rows.index and bool(rows.PitInLap[L])],
        "pos": [int(p) if np.isfinite(p) else 0 for p in pos],
    }


def build_payload(ctx: RaceContext, counter: pd.DataFrame, driver: str, fork_lap: int,
                  race_key: str) -> dict:
    """Race data for the page. Both races share one clock, so gaps are exact at
    every lap line; positions within a lap are estimated by the page."""
    start = max(2, int(fork_lap))
    first = max(1, start - LEAD_IN)
    laps = range(first, ctx.n + 1)

    def real_clock(d: str, last: int) -> list[float]:
        c = ctx.clock.loc[first:last, d].tolist()
        for i in range(len(c) - 2, -1, -1):          # first laps missing from the data
            if not np.isfinite(c[i]):
                c[i] = c[i + 1] - ctx.typical
        return c

    sim_laps = (counter[counter.LapNumber >= start]
                .pivot_table(index="LapNumber", columns="Driver", values="LapTime", aggfunc="first"))
    cars = {}
    for d in sim_laps.columns:
        c = real_clock(d, start - 1)
        if not c or not np.isfinite(c[-1]):
            continue
        for t in sim_laps[d].reindex(range(start, ctx.n + 1)):
            if not np.isfinite(t):
                break
            c.append(c[-1] + float(t))
        cars[d] = _car(counter[counter.Driver == d], c, first)
        cars[d]["fin"] = d == driver or ctx.finished(d)

    last = ctx.last_lap[driver]
    ghost = _car(ctx.df[ctx.df.Driver == driver], real_clock(driver, last), first)
    ghost["fin"] = ctx.finished(driver)

    # Everyone else's real race, so the ghost's position is counted live like yours.
    real = {}
    for d in ctx.clock.columns.drop(driver):
        c = real_clock(d, ctx.last_lap[d])
        if c and np.isfinite(c).all():
            pits = ctx.df[(ctx.df.Driver == d) & ctx.df.PitInLap & (ctx.df.LapNumber >= first)]
            real[d] = {"c": c, "p": [int(L) for L in pits.LapNumber], "fin": ctx.finished(d)}

    everyone = [*cars.values(), *real.values(), ghost]
    zero = min(min(x["c"]) for x in everyone)
    for x in everyone:
        x["c"] = [round(t - zero, 2) for t in x["c"]]
    story, why = explain(ctx, counter, driver, start, first)
    for e in story:
        e["t"] = round(e["t"] - zero, 2)

    clean = ctx.df[~ctx.df.PitInLap & ~ctx.df.PitOutLap]
    usual = (clean.groupby("LapNumber").LapTime.median().reindex(range(1, ctx.n + 1))
             .interpolate(limit_direction="both"))
    return {
        "track": TRACK_KEY[race_key], "pts": track_points(race_key),
        "hero": driver, "name": SURNAME.get(driver, driver),
        "n": ctx.n, "B": first, "T": round(ctx.typical, 2),
        "med": [round(float(usual[L]), 1) for L in laps],
        "status": [int(ctx.status[L]) for L in laps],
        "cars": cars, "ghost": ghost, "real": real, "story": story, "why": why,
        "out": None if ghost["fin"] else last,
    }
