"""Backtest: at every real green-flag stop, predict the driver's total time over
the in-lap plus the next 10 laps, and compare with what really happened.

New engine: tyre model, field pace and pit cost are fitted WITHOUT the tested
driver, whose offset uses only laps before the stop. Field pace on the predicted
laps comes from the other cars, as it does in the simulator.
Old engine: simulator.engine.simulate with the same stop forced.

Run:  python scripts/backtest.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "models")]
warnings.filterwarnings("ignore")
from simulator.engine import list_races, load_race, simulate as old_simulate
from simulator.playable import DRY, RaceContext, tyre_effect

H = 10
rows = []
for race in list_races():
    df = load_race(race)
    for d in df.Driver.unique():
        me = df[df.Driver == d].set_index("LapNumber").sort_index()
        for p in me.index[me.PitInLap]:
            w = range(int(p), int(p) + H + 1)
            if p < 8 or not all(L in me.index for L in w):
                continue
            a = me.loc[list(w)]
            if (a.TrackStatus != 1).any() or a.PitInLap.sum() != 1:
                continue
            comp = a.Compound.iloc[1]
            if comp not in DRY or a.Compound.iloc[0] not in DRY:
                continue
            ctx = RaceContext(df, fit_df=df[df.Driver != d])
            pre = me[(me.index < p) & ~me.PitInLap & ~me.PitOutLap & (me.TrackStatus == 1)].tail(12)
            if len(pre) < 4:
                continue
            off = np.median([r.LapTime - tyre_effect(ctx.beta, r.Compound, r.TyreLife) - ctx.field[L]
                             for L, r in pre.iterrows()])
            new = sum(ctx.field[L] + off + tyre_effect(ctx.beta, r.Compound, r.TyreLife)
                      for L, r in a.iterrows()) + ctx.pit_in + ctx.pit_out
            _, s = old_simulate(df, int(p), d, force_pit_lap=int(p), force_compound=comp)
            s = s[(s.Driver == d) & s.LapNumber.isin(list(w))]
            rows.append(dict(race=race, driver=d, lap=int(p), old=s.LapTime.sum() - a.LapTime.sum(),
                             new=new - a.LapTime.sum()))
r = pd.DataFrame(rows)
print(f"{len(r)} real stops, error in total time over {H + 1} laps (seconds)")
print(pd.DataFrame({k: {"mean abs error": r[k].abs().mean(), "median abs error": r[k].abs().median(),
                        "bias": r[k].mean(), "within 5s": f"{(r[k].abs() < 5).mean():.0%}"}
                    for k in ("old", "new")}).to_string())
print(r.assign(old=r.old.abs(), new=r.new.abs()).groupby("race")[["old", "new"]].agg(["mean", "count"]).round(1).to_string())
