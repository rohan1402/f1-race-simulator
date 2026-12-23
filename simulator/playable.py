"""
F1 Race Rewind: playable race engine
====================================
A race you step through one lap at a time. Each step takes an action
(stay out, or box for a compound) and returns the next race state.

How it works
------------
1. Race clock. LapTime and GapToLeader are combined into one elapsed-time
   clock per car, so laps missing from the data no longer shift the field.
2. Pace. Your lap = field pace that lap + your driver's offset + tyre effect.
   Tyre effects are fitted inside each race (driver and lap effects removed)
   and shrunk toward the average of all demo races when data is thin.
3. Pit stops. In-lap and out-lap costs are medians measured in the same race.
4. Safety car. Cars close up behind the queue and nobody overtakes, so cars that
   go by while you are in the pits stay ahead. Under a red flag the race stops and
   everyone lines up again in order.
5. Passing. One car per lap, from close behind, and only on a lap quick enough
   to get alongside. The chance grows with the pace advantage, fitted to the real
   passes in the same race. Chances add up while you are stuck, and the pass
   happens once they reach PASS_LEVEL. Check it with scripts/check_passing.py.
6. Rivals. They follow their real race, and pass you by the same rule.

Until your first decision that differs from history, the real race is replayed.

Hand-set assumptions (not learned): SC_PIT_FACTOR, FOLLOW_GAP, IN_TROUBLE,
RECOVERY. Rivals do not change their pit strategy in response to you.
"""
from __future__ import annotations

from copy import copy
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).parent.parent / "data" / "demo"
DRY = ["SOFT", "MEDIUM", "HARD"]
STAY = "STAY"

SC_PIT_FACTOR = 0.55     # a stop costs less while the field is slow
FOLLOW_GAP = 0.5         # seconds behind a car you cannot pass
PASS_RANGE = 1.5         # start the lap this close to pass (98% of real passes did)
PASS_LEVEL = 0.7         # a pass happens once it is this likely (set to match real pass counts)
PASS_STEEPNESS = 2.0     # how fast the chance rises with pace (fit on all six races)
IN_TROUBLE = 5.0         # s/lap slower than you: anyone can go past, any time
RECOVERY = 0.3           # s/lap a held-up rival can win back

OUTPUT_COLS = [
    "RaceName", "Season", "RoundNumber", "Driver", "LapNumber", "Position",
    "LapTime", "Compound", "TyreLife", "PitInLap", "PitOutLap",
    "TotalPitStops", "GapToLeader", "TrackStatus",
]


# ── Tyre model ────────────────────────────────────────────────────────────────

def _green(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dry racing laps: green flag, no pit in/out, no big outliers."""
    status = df.groupby("LapNumber")["TrackStatus"].transform(lambda s: s.mode()[0])
    q = df[(df.TrackStatus == 1) & (status == 1) & ~df.PitInLap & ~df.PitOutLap
           & (df.LapNumber > 3) & df.Compound.isin(DRY)].copy()
    med = q.groupby("LapNumber")["LapTime"].transform("median")
    return q[(q.LapTime - med).abs() < 4]


def _tyre_design(q: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Two-way demeaned (driver, lap) design: [soft, hard, age_s, age_m, age_h]."""
    X = np.column_stack(
        [(q.Compound == "SOFT") * 1.0, (q.Compound == "HARD") * 1.0]
        + [(q.Compound == c) * q.TyreLife.astype(float) for c in DRY])
    Z = np.column_stack([X, q.LapTime.values])
    d, l = pd.factorize(q.Driver)[0], pd.factorize(q.LapNumber)[0]
    for _ in range(60):
        for g in (d, l):
            n = np.bincount(g)
            Z = Z - np.column_stack(
                [np.bincount(g, Z[:, j]) / n for j in range(Z.shape[1])])[g]
    return Z[:, :-1], Z[:, -1]


@lru_cache(maxsize=1)
def _pooled_tyres() -> np.ndarray:
    A, b = np.zeros((5, 5)), np.zeros(5)
    for p in sorted(DEMO_DIR.glob("*.parquet")):
        q = _green(pd.read_parquet(p))
        if len(q) < 200:
            continue
        X, y = _tyre_design(q)
        A += X.T @ X
        b += X.T @ y
    beta = np.linalg.solve(A + np.eye(5) * 1e-3, b)
    beta[2:] = np.clip(beta[2:], 0.0, None)
    return beta


def fit_tyres(df: pd.DataFrame) -> np.ndarray:
    """Per-race tyre effects, shrunk toward the pooled estimate."""
    prior = _pooled_tyres()
    q = _green(df)
    if len(q) < 100:
        return prior
    X, y = _tyre_design(q)
    P = np.diag([20.0, 20.0, 4000.0, 4000.0, 4000.0])
    beta = np.linalg.solve(X.T @ X + P, X.T @ y + P @ prior)
    beta[2:] = np.clip(beta[2:], 0.0, None)
    return beta


def tyre_effect(beta: np.ndarray, compound: str, age: float) -> float:
    """Seconds per lap relative to a brand-new medium."""
    if compound not in DRY:
        return 0.0
    off = {"SOFT": beta[0], "MEDIUM": 0.0, "HARD": beta[1]}[compound]
    return float(off + beta[2 + DRY.index(compound)] * age)


def pass_chance(gain, need: float):
    """Chance of a pass on one lap, for a car gaining this many seconds a lap."""
    return 1 / (1 + np.exp(-PASS_STEEPNESS * (np.clip(gain, -5, 10) - need)))


# ── Race context: everything read from history ────────────────────────────────

class RaceContext:
    def __init__(self, df: pd.DataFrame, fit_df: pd.DataFrame | None = None):
        self.df = df
        fit_df = df if fit_df is None else fit_df
        self.n = int(df.LapNumber.max())
        self.race = str(df.RaceName.iloc[0])
        laps = range(1, self.n + 1)
        piv = lambda c, d=df: d.pivot_table(index="LapNumber", columns="Driver",
                                            values=c, aggfunc="first").reindex(laps)
        lt, gap = piv("LapTime"), piv("GapToLeader")
        self.status = (df.groupby("LapNumber").TrackStatus
                         .agg(lambda s: int(s.mode()[0])).reindex(laps).ffill().astype(int))
        self.rows = {(r.Driver, int(r.LapNumber)): r for r in df.itertuples(index=False)}
        self.last_lap = df.groupby("Driver").LapNumber.max().astype(int).to_dict()

        # Reference clock. step = lap time minus change in gap, equal for all cars.
        link = lt - gap.diff()
        step = link.median(axis=1)
        step.loc[1] = lt.loc[1].min()
        self.typical = typical = float(lt.stack().median())
        step = step.fillna(lt.median(axis=1)).fillna(typical)
        self.clock = self._build_clock(lt, gap, step)
        # Red flag: when no car has two laps in a row across a lap, nothing says how
        # long the stop was. If that leaves impossible laps, add the missing time to
        # everyone, and treat the lap as a red flag and the slow restart as a safety car.
        for L in link.index[1:][link.count(axis=1).iloc[1:] == 0]:
            fastest = self.clock.diff().loc[L - 1:L + 1].min().min()
            if fastest >= 0.7 * typical:
                continue
            step.loc[L] += 1.6 * typical - fastest      # leaves time for the field to close up
            self.clock = self._build_clock(lt, gap, step)
            # Cars with no restart lap: copy it from the nearest car, so order holds.
            after = self.clock.loc[L + 1]
            known = after[lt.loc[L + 1].notna()].dropna()
            for d in after.dropna().index.difference(known.index):
                near = (known - after[d]).abs().idxmin()
                self.clock.loc[L, d] = after[d] - lt.loc[L + 1, near]
            self.status.loc[L] = 5
            lead = self.clock.min(axis=1).diff()
            while L < self.n and lead[L + 1] > 1.25 * typical:
                L += 1
                self.status.loc[L] = 4
        self.leader = self.clock.min(axis=1)

        # Field pace with tyres removed
        self.beta = fit_tyres(fit_df)
        q = fit_df[~fit_df.PitInLap & ~fit_df.PitOutLap].copy()
        q["clean"] = q.LapTime - [tyre_effect(self.beta, c, a)
                                  for c, a in zip(q.Compound, q.TyreLife)]
        c = q.pivot_table(index="LapNumber", columns="Driver", values="clean").reindex(laps)
        self.clean = c
        self.field = c.median(axis=1).interpolate(limit_direction="both")
        self.quick = q.pivot_table(index="LapNumber", columns="Driver", values="LapTime"
                                   ).reindex(laps).quantile(0.1, axis=1).fillna(self.field)

        # Pit cost measured in this race on green laps
        ins, outs = [], []
        for r in fit_df[fit_df.PitInLap].itertuples():
            L = int(r.LapNumber)
            if L < 3 or L + 1 > self.n or self.status[L] != 1 or self.status[L + 1] != 1:
                continue
            a, b = self.rows.get((r.Driver, L)), self.rows.get((r.Driver, L + 1))
            if a is None or b is None:
                continue
            off = self.offset(r.Driver, L)
            ins.append(a.LapTime - self.field[L] - off
                       - tyre_effect(self.beta, a.Compound, a.TyreLife))
            outs.append(b.LapTime - self.field[L + 1] - off
                        - tyre_effect(self.beta, b.Compound, b.TyreLife))
        self.pit_in = float(np.median(ins)) if len(ins) >= 3 else 4.0
        self.pit_out = float(np.median(outs)) if len(outs) >= 3 else 18.0

    def _build_clock(self, lt: pd.DataFrame, gap: pd.DataFrame, step: pd.Series) -> pd.DataFrame:
        """Elapsed race time per car at the end of every lap."""
        ref = step.cumsum()
        clock = gap.add(ref, axis=0)
        # Missing laps: step back from the next known lap, then interpolate.
        # (Gaps are re-based when the leader's lap is missing; elapsed time is not.)
        for L in range(self.n - 1, 0, -1):
            clock.loc[L] = clock.loc[L].fillna(clock.loc[L + 1] - lt.loc[L + 1])
        clock = clock.interpolate(limit_area="inside")
        early = clock.sub(ref, axis=0).bfill(limit=3).add(ref, axis=0)
        return clock.fillna(early)

    def finished(self, driver: str) -> bool:
        """True if the driver took the flag, including cars one or more laps down."""
        last = self.last_lap[driver]
        return last == self.n or bool(
            self.clock.at[last, driver] > self.leader[self.n] - 0.9 * self.typical)

    @cached_property
    def full(self) -> pd.DataFrame:
        """The clock with cars that finished a lap or more down carried on to the last
        lap at their usual pace, so they still count when positions are worked out."""
        clock = self.clock.copy()
        for d, last in self.last_lap.items():
            clock.loc[clock.index > last, d] = np.nan
            if last < self.n and self.finished(d):
                for L in range(last + 1, self.n + 1):
                    clock.loc[L, d] = clock.at[L - 1, d] + self.field[L] + self.offset(d, L)
        return clock

    def offset(self, driver: str, lap: int, before_only: bool = False,
               source: pd.DataFrame | None = None) -> float:
        """Driver pace relative to the field, tyres removed, near this lap."""
        src = self.clean if source is None else source
        if driver not in src:
            return 0.0
        d = (src[driver] - self.field)[self.status == 1].dropna()
        d = d[d.index < lap] if before_only else d
        near = d[(d.index >= lap - 12) & (d.index <= lap + 12)]
        use = near if len(near) >= 4 else d
        return float(use.median()) if len(use) else 0.0

    @cached_property
    def pace(self) -> dict[tuple[str, int], float]:
        """`offset` for every driver and lap, worked out once."""
        return {(d, L): self.offset(d, L) for d in self.last_lap for L in range(1, self.n + 1)}

    @cached_property
    def pass_need(self) -> float:
        """Pace advantage (s/lap) that gives an even chance of a pass at this track.

        Set so that, over every lap of the real race where a car was close and quick
        enough to get alongside, the expected number of passes equals the real one."""
        gains, passes = [], 0
        for L in range(4, self.n + 1):
            if self.status[L] != 1:
                continue
            before, after = self.clock.loc[L - 1], self.clock.loc[L]
            cars = sorted((d for d in self.clock.columns if self._racing(d, L)), key=before.get)
            for ahead, d in zip(cars, cars[1:]):
                gap = before[d] - before[ahead]
                if gap > PASS_RANGE:
                    continue
                r = self.rows[d, L]
                pace = (self.field[L] + self.offset(d, L)
                        + tyre_effect(self.beta, r.Compound, r.TyreLife))
                gain = after[ahead] - before[ahead] - pace
                if gain > gap:
                    gains.append(gain)
                    passes += after[d] < after[ahead]
        low, high = 0.0, 10.0
        for _ in range(40):
            need = (low + high) / 2
            if pass_chance(np.array(gains), need).sum() > passes:
                low = need
            else:
                high = need
        return (low + high) / 2

    def _racing(self, driver: str, lap: int) -> bool:
        """On track, with no pit stop on this lap or the one before."""
        rows = [self.rows.get((driver, L)) for L in (lap - 1, lap)]
        return all(r is not None and not r.PitInLap and not r.PitOutLap for r in rows)

    def compounds_at(self, lap: int) -> list[str]:
        """Dry compounds you may fit: only when the field is on dry tyres."""
        near = self.df[self.df.LapNumber.between(lap - 1, lap + 2)]
        return DRY if near.Compound.isin(DRY).mean() > 0.5 else []


# ── Playable race ─────────────────────────────────────────────────────────────

class PlayableRace:
    """Step through a race. `lap` is the last completed lap."""

    def __init__(self, df: pd.DataFrame, driver: str, start_lap: int,
                 ctx: RaceContext | None = None):
        self.ctx = ctx or RaceContext(df)
        self.df, self.driver = df, driver
        if self.ctx.last_lap.get(driver, 0) < start_lap - 1:
            raise ValueError(f"{driver} had already retired by lap {start_lap}.")
        self.lap = max(1, start_lap - 1)
        self.start = self.lap + 1
        row = self._row(driver, self.lap)
        self.compound, self.age = str(row.Compound), int(row.TyreLife)
        self.stops, self.out_lap = int(row.TotalPitStops), self._boxes(driver, self.lap)
        if self.out_lap:                       # stopped on the lap just finished
            nxt = self._row(driver, self.lap + 1)
            self.compound, self.age = str(nxt.Compound), 0
        self.diverged = False
        self.t = self.ctx.full.loc[self.lap].dropna().to_dict()
        self.pressure: dict[str, float] = {}   # chances so far, per rival in a close fight
        self.records: list[dict] = []
        self.log: list[tuple[int, str]] = []

    def _row(self, d: str, lap: int):
        """Historical row, or the nearest one when that lap is missing."""
        for k in range(self.ctx.n):
            for L in (lap - k, lap + k):
                r = self.ctx.rows.get((d, L))
                if r is not None:
                    return r
        raise KeyError(d)

    def _boxes(self, d: str, lap: int) -> bool:
        """True if the driver really pitted on this lap. A missing lap is not a stop."""
        r = self.ctx.rows.get((d, lap))
        return r is not None and bool(r.PitInLap)

    def fork(self) -> PlayableRace:
        """A second race that is the same up to now."""
        other = copy(self)
        other.pressure, other.records, other.log = dict(self.pressure), [*self.records], [*self.log]
        return other

    @property
    def finished(self) -> bool:
        return self.lap >= self.ctx.n

    @property
    def broke_tyre_rule(self) -> bool:
        """A dry race must use two dry compounds (waived once wet tyres are used)."""
        d = self.df[(self.df.Driver == self.driver) & (self.df.LapNumber < self.start)]
        used = set(d.Compound) | {self.compound} | {
            r["Compound"] for r in self.records if r["Driver"] == self.driver}
        return not used & {"INTER", "WET"} and len(used & set(DRY)) < 2

    def next_status(self) -> int:
        return int(self.ctx.status.get(min(self.lap + 1, self.ctx.n), 1))

    def history_action(self) -> str:
        """What the real team did on the coming lap."""
        L = self.lap + 1
        r = self.ctx.rows.get((self.driver, L))
        if r is None or not r.PitInLap or L >= self.ctx.n:
            return STAY
        return str(self._row(self.driver, L + 1).Compound)

    def step(self, action: str = STAY) -> dict:
        if self.finished:
            raise RuntimeError("Race finished.")
        ctx, me, L = self.ctx, self.driver, self.lap + 1
        status = int(ctx.status[L])
        pit = action != STAY
        if action != self.history_action() or ctx.last_lap[me] < L:
            self.diverged = True

        prev, new = self.t, {}
        for d in prev:                          # rivals follow their real laps
            if d == me or not np.isfinite(ctx.full.at[L, d]):
                continue
            real, before = ctx.full.at[L, d], ctx.full.at[self.lap, d]
            late = max(0.0, prev[d] - before)
            # Only a safety car or red flag closes the field up in one lap.
            new[d] = real + max(0.0, late - (late if status in (4, 5) else RECOVERY))

        used, used_age = self.compound, self.age + 1
        if not self.diverged:
            new[me] = float(ctx.clock.at[L, me])
            r = self._row(me, L)
            used, used_age = str(r.Compound), int(r.TyreLife)
        else:
            new[me] = self._my_time(L, status, pit, prev, new)
            if status not in (4, 5):
                self._race(prev, new, pit, status)

        order = sorted(new, key=new.get)
        lead = new[order[0]]
        for pos, d in enumerate(order, 1):
            if d != me and ctx.last_lap[d] < L:    # took the flag a lap or more down
                continue
            r = ctx.rows.get((d, L)) or self._row(d, L)
            mine = d == me
            self.records.append({
                "RaceName": ctx.race, "Season": int(r.Season),
                "RoundNumber": int(r.RoundNumber), "Driver": d, "LapNumber": L,
                "Position": float(pos), "LapTime": round(new[d] - prev[d], 3),
                "Compound": used if mine else str(r.Compound),
                "TyreLife": used_age if mine else int(r.TyreLife),
                "PitInLap": pit if mine else bool(r.PitInLap and r.LapNumber == L),
                "PitOutLap": self.out_lap if mine else bool(r.PitOutLap and r.LapNumber == L),
                "TotalPitStops": self.stops + pit if mine else int(r.TotalPitStops),
                "GapToLeader": round(new[d] - lead, 3), "TrackStatus": status})

        if pit:
            self.log.append((L, f"Boxed for {action}"))
            self.compound, self.age, self.stops = action, 0, self.stops + 1
        else:
            self.compound, self.age = used, used_age
        self.out_lap, self.t, self.lap = pit, new, L
        return next(r for r in reversed(self.records) if r["Driver"] == me)

    def _my_time(self, L, status, pit, prev, new) -> float:
        ctx, me = self.ctx, self.driver
        cost = pit * ctx.pit_in + self.out_lap * ctx.pit_out
        if status in (4, 5, 6, 7):
            cost *= SC_PIT_FACTOR
        if status == 5:                           # race stopped: line up in order
            ahead = [new[d] for d in new if prev[d] < prev[me]]
            line_up = max(ahead) + FOLLOW_GAP if ahead else float(ctx.leader[L])
            return max(line_up, prev[me] + ctx.quick[L])   # far back: drive the lap first
        if status == 4:
            t = prev[me] + float(ctx.quick[L]) + (0.0 if pit else cost)
            t = max(t, float(ctx.leader[L]))      # the safety car sets the front
            # Join the queue, no overtaking. Not in it: cars in the pits, or losing a
            # whole pit stop on this lap (Hamilton's 50s stop, Germany 2019).
            laps = {d: new[d] - prev[d] for d in new}
            crawl = (SC_PIT_FACTOR * (ctx.pit_in + ctx.pit_out)
                     + max(ctx.leader[L] - ctx.leader[L - 1], np.median(list(laps.values()))))
            # Cars that went by while you were stopped are ahead of you in it (only
            # laps really in the data can show that; missing ones are estimates).
            out = SC_PIT_FACTOR * ctx.pit_out * self.out_lap
            ahead = [new[d] for d in new
                     if (prev[d] < prev[me] or ((d, L) in ctx.rows
                         and not self._boxes(d, L - 1) and prev[d] < prev[me] + out))
                     and laps[d] < crawl and not self._boxes(d, L)]
            if ahead:
                t = max(t, max(ahead) + FOLLOW_GAP)
            return t + (cost if pit else 0.0)     # leave the queue for the pits
        return (prev[me] + float(ctx.field[L]) + ctx.pace[me, L]
                + tyre_effect(ctx.beta, self.compound, self.age + 1) + cost)

    def _race(self, prev, new, pit, status) -> None:
        """No driving through each other. See rule 5 at the top of the file."""
        before, self.pressure = self.pressure, {}
        if pit or self.out_lap:
            return
        me, L = self.driver, self.lap + 1
        my_lap = new[me] - prev[me]

        def can_pass(rival: str, gain: float) -> bool:
            """Add this lap's chance to the pressure; pass once it is high enough."""
            if gain > IN_TROUBLE:
                return True
            gap = abs(prev[me] - prev[rival])
            if gap > PASS_RANGE:
                return False
            failed = 1 - before.get(rival, 0.0)
            if status != 1 or gain <= gap:        # yellow flag or too slow: pressure waits
                self.pressure[rival] = 1 - failed
                return False
            failed *= 1 - pass_chance(gain, self.ctx.pass_need)
            self.pressure[rival] = 1 - failed
            return failed <= 1 - PASS_LEVEL

        ahead = sorted((d for d in new if prev[d] < prev[me]), key=prev.get, reverse=True)
        behind = sorted((d for d in new if prev[d] > prev[me]), key=prev.get)

        # Cars ahead, nearest first: pass one at most, then queue behind the next.
        passed = []
        for d in ahead:
            if self._boxes(d, L) or self._boxes(d, L - 1) or new[me] >= new[d] + FOLLOW_GAP:
                continue
            gain = new[d] - prev[d] - my_lap
            clear = can_pass(d, gain) and (gain > IN_TROUBLE or not passed)
            if clear and new[me] < new[d]:
                passed.append(d)
            else:
                new[me] = new[d] + FOLLOW_GAP

        # Cars behind, nearest first: pass you, or queue up in line.
        tail = new[me]
        for d in passed + behind:
            if new[d] >= tail + FOLLOW_GAP:
                continue
            if (d not in passed and can_pass(d, my_lap - (new[d] - prev[d]))
                    and tail == new[me] and new[d] < new[me]):
                continue
            tail += FOLLOW_GAP
            new[d] = tail

    def standings(self) -> pd.DataFrame:
        if self.records:
            d = pd.DataFrame([r for r in self.records if r["LapNumber"] == self.lap])
        else:
            lead = min(self.t.values())
            d = pd.DataFrame([{
                "Driver": k, "GapToLeader": round(v - lead, 3),
                "Compound": self._row(k, self.lap).Compound,
                "TyreLife": int(self._row(k, self.lap).TyreLife)} for k, v in self.t.items()])
            d["Position"] = d.GapToLeader.rank(method="first")
        d["Position"] = d.Position.astype(int)
        return d.sort_values("Position").reset_index(drop=True)

    def result(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        pre = self.df[self.df.LapNumber < self.start][OUTPUT_COLS]
        sim = pd.DataFrame(self.records)[OUTPUT_COLS]
        return self.df[OUTPUT_COLS].copy(), pd.concat([pre, sim], ignore_index=True)


# ── One-shot what-if ──────────────────────────────────────────────────────────

def simulate(race_df, fork_lap, intervention_driver, force_pit_lap=None,
             force_compound=None, block_pit_until=None, ctx=None, **_):
    """Run one strategy change to the flag. The change replaces the driver's next
    real stop; later real stops are kept. Fully deterministic."""
    race = PlayableRace(race_df, intervention_driver, max(2, fork_lap), ctx)
    n = race.ctx.n
    d = race_df[race_df.Driver == intervention_driver].set_index("LapNumber").sort_index()
    plan = {int(L): str(race._row(intervention_driver, int(L) + 1).Compound)
            for L in d.index[d.PitInLap] if fork_lap <= L < n}
    if force_pit_lap is not None:
        if plan:
            plan.pop(min(plan))
        plan = {L: c for L, c in plan.items() if L > force_pit_lap + 5}
        plan[int(force_pit_lap)] = force_compound or "HARD"
    elif block_pit_until is not None:
        late = sorted(L for L in plan if L < block_pit_until)
        if late:
            comp = plan[late[-1]]
            for L in late:
                plan.pop(L)
            plan[int(block_pit_until)] = comp
    while not race.finished:
        race.step(plan.get(race.lap + 1, STAY))
    return race.result()
