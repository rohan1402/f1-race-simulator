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
4. Safety car. Cars close up behind the queue and nobody overtakes.
5. Rivals. They follow their real race, but cannot drive through you: a pass
   needs a clear pace advantage.

Until your first decision that differs from history, the real race is replayed.

Hand-set assumptions (not learned): SC_PIT_FACTOR, FOLLOW_GAP, PASS_ADVANTAGE,
RECOVERY. Rivals do not change their pit strategy in response to you.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).parent.parent / "data" / "demo"
DRY = ["SOFT", "MEDIUM", "HARD"]
STAY = "STAY"

SC_PIT_FACTOR = 0.55     # a stop costs less while the field is slow
FOLLOW_GAP = 0.5         # seconds behind a car you cannot pass
PASS_ADVANTAGE = {"Monaco Grand Prix": 2.5}   # s/lap needed to pass
PASS_DEFAULT = 1.0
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
        step = (lt - gap.diff()).median(axis=1)
        step.loc[1] = lt.loc[1].min()
        step = step.fillna(lt.median(axis=1)).fillna(lt.stack().median())
        ref = step.cumsum()
        clock = gap.add(ref, axis=0)
        # Missing laps: step back from the next known lap, then interpolate.
        # (Gaps are re-based when the leader's lap is missing; elapsed time is not.)
        for L in range(self.n - 1, 0, -1):
            clock.loc[L] = clock.loc[L].fillna(clock.loc[L + 1] - lt.loc[L + 1])
        self.clock = clock.interpolate(limit_area="inside")
        early = self.clock.sub(ref, axis=0).bfill(limit=3).add(ref, axis=0)
        self.clock = self.clock.fillna(early)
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
        self.stops, self.out_lap = int(row.TotalPitStops), bool(row.PitInLap)
        if self.out_lap:                       # stopped on the lap just finished
            nxt = self._row(driver, self.lap + 1)
            self.compound, self.age = str(nxt.Compound), 0
        self.diverged = False
        self.t = self.ctx.clock.loc[self.lap].dropna().to_dict()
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
            if d == me or ctx.last_lap[d] < L:
                continue
            real, before = ctx.clock.at[L, d], ctx.clock.at[self.lap, d]
            late = max(0.0, prev[d] - before)
            new[d] = real + max(0.0, late - (RECOVERY if status == 1 else late))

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
        return self.records[-len(order):][order.index(me)]

    def _my_time(self, L, status, pit, prev, new) -> float:
        ctx, me = self.ctx, self.driver
        cost = pit * ctx.pit_in + self.out_lap * ctx.pit_out
        if status in (4, 5, 6, 7):
            cost *= SC_PIT_FACTOR
        if status in (4, 5):
            t = prev[me] + float(ctx.quick[L]) + cost
            t = max(t, float(ctx.leader[L]))      # the safety car sets the front
            if not pit:
                ahead = [new[d] for d in new if prev[d] < prev[me]
                         and not self._row(d, L).PitInLap]
                if ahead:                         # join the queue, no overtaking
                    t = max(t, max(ahead) + FOLLOW_GAP)
            return t
        return (prev[me] + float(ctx.field[L]) + ctx.offset(me, L)
                + tyre_effect(ctx.beta, self.compound, self.age + 1) + cost)

    def _race(self, prev, new, pit, status) -> None:
        """No driving through each other: a pass needs a pace advantage."""
        ctx, me = self.ctx, self.driver
        need = PASS_ADVANTAGE.get(ctx.race, PASS_DEFAULT) if status == 1 else 99.0
        if pit or self.out_lap:
            return
        my_lap = new[me] - prev[me]
        for d in sorted((x for x in new if x != me and prev[x] < prev[me]),
                        key=prev.get, reverse=True):
            r = self._row(d, L := self.lap + 1)
            if new[me] < new[d] + FOLLOW_GAP and not (r.PitInLap or r.PitOutLap):
                if (new[d] - prev[d]) - my_lap < need:
                    new[me] = new[d] + FOLLOW_GAP
        for d in sorted((x for x in new if x != me and prev[x] > prev[me]), key=prev.get):
            if new[d] < new[me] + FOLLOW_GAP:
                if my_lap - (new[d] - prev[d]) < need:
                    new[d] = new[me] + FOLLOW_GAP

    def standings(self) -> pd.DataFrame:
        if self.records:
            d = pd.DataFrame([r for r in self.records if r["LapNumber"] == self.lap])
        else:
            lead = min(self.t.values())
            d = pd.DataFrame([{
                "Driver": k, "GapToLeader": round(v - lead, 3),
                "Compound": self._row(k, self.lap).Compound,
                "TyreLife": int(self._row(k, self.lap).TyreLife)} for k, v in self.t.items()])
        d = d.sort_values("GapToLeader").reset_index(drop=True)
        d["Position"] = range(1, len(d) + 1)
        return d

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
