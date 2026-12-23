"""Check overtaking against the real races.

Takes over each driver from three points in the race, keeps the real pit stops,
and lets the engine drive to the flag. On-track passes and the finishing position
are then compared with what that driver really did.

Run:  python scripts/check_passing.py
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "models")]
warnings.filterwarnings("ignore")
from simulator.engine import list_races, load_race
from simulator.playable import PlayableRace, RaceContext


def check(race: str) -> list[dict]:
    df = load_race(race)
    ctx = RaceContext(df)
    rows = []
    for me in df.Driver.unique():
        for start in (8, ctx.n // 3, ctx.n // 2):
            end = ctx.last_lap[me]
            if end < start + 10:
                continue
            run = PlayableRace(df, me, start, ctx)
            run.diverged = True                    # simulate, do not replay
            made = lost = real_made = real_lost = 0
            while run.lap < end:
                was = run.t
                run.step(run.history_action())
                L, now = run.lap, run.t
                if ctx.status[L] != 1 or not ctx._racing(me, L):
                    continue
                r0, r1 = ctx.clock.loc[L - 1], ctx.clock.loc[L]
                for d in now:
                    if d != me and ctx._racing(d, L):
                        made += was[d] < was[me] and now[d] > now[me]
                        lost += was[d] > was[me] and now[d] < now[me]
                        real_made += r0[d] < r0[me] and r1[d] > r1[me]
                        real_lost += r0[d] > r0[me] and r1[d] < r1[me]
            place = sum(t < run.t[me] for t in run.t.values())
            real = sum(ctx.clock.at[end, d] < ctx.clock.at[end, me] for d in run.t)
            rows.append(dict(race=race, need=ctx.pass_need, made=made, real_made=real_made, lost=lost,
                             real_lost=real_lost, places_off=abs(place - real)))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        r = pd.DataFrame([x for rows in pool.map(check, list_races()) for x in rows])
    r["runs"] = 1
    how = {"runs": "sum", "need": "mean", "made": "mean", "real_made": "mean", "lost": "mean",
           "real_lost": "mean", "places_off": "mean"}
    print("On-track passes per run, and finishing places away from the real result")
    print("need = pace advantage (s/lap) for an even chance of a pass on one lap\n")
    print(pd.concat([r.groupby("race").agg(how), r.assign(race="All races").groupby("race").agg(how)])
          .round(2).to_string())
