"""Explains a what-if race while it plays: what changed, who passed whom, and why.

Every sentence comes from the lap data. A reason is only given when the data shows one
(tyres, pit stops, safety cars). Otherwise the caption just says what happened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.playable import PlayableRace, RaceContext

SURNAME = {
    "ALB": "Albon", "ALO": "Alonso", "BOT": "Bottas", "GAS": "Gasly", "GIO": "Giovinazzi",
    "GRO": "Grosjean", "HAM": "Hamilton", "HUL": "Hulkenberg", "KUB": "Kubica", "KVY": "Kvyat",
    "LAT": "Latifi", "LAW": "Lawson", "LEC": "Leclerc", "MAG": "Magnussen", "MSC": "Schumacher",
    "NOR": "Norris", "OCO": "Ocon", "PER": "Perez", "PIA": "Piastri", "RAI": "Raikkonen",
    "RIC": "Ricciardo", "RUS": "Russell", "SAI": "Sainz", "SAR": "Sargeant", "STR": "Stroll",
    "TSU": "Tsunoda", "VER": "Verstappen", "VET": "Vettel", "ZHO": "Zhou",
}
TYRE = {"SOFT": "softs", "MEDIUM": "mediums", "HARD": "hards",
        "INTER": "intermediates", "WET": "wets"}
DRY = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}      # softest first
NUMBER = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
SLOW = (4, 5, 6, 7)                            # safety car, red flag, virtual safety car
SPACING = 22                                   # race seconds each caption stays up, at least
OVERTAKEN = 4                                  # rank of a caption where the real car is passed


def _names(codes) -> str:
    n = [SURNAME.get(c, c) for c in codes]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]


def _tyre(row) -> str | None:
    """'16-lap-old mediums', or None if the data does not say."""
    if row is None or row.Compound not in TYRE:
        return None
    age = int(row.TyreLife)
    return ("new " if age <= 1 else f"{age}-lap-old ") + TYRE[row.Compound]


def _better_tyre(a, b) -> bool:
    """True if car a has a clear tyre advantage over car b."""
    if a is None or b is None or a.Compound not in TYRE or b.Compound not in TYRE:
        return False
    if (a.Compound in DRY) != (b.Compound in DRY):
        return True
    fresher, softer = b.TyreLife - a.TyreLife, DRY.get(b.Compound, 0) - DRY.get(a.Compound, 0)
    return fresher >= (4 if softer == 0 else -8 if softer > 0 else 10)


class _Race:
    """One version of the race (yours or the real one), seen from one driver."""

    def __init__(self, ctx: RaceContext, me: str, clock: pd.DataFrame, rows: dict, you: bool):
        self.ctx, self.me, self.clock, self.rows, self.you = ctx, me, clock, rows, you
        name = SURNAME.get(me, me)
        self.subj, self.obj = ("You", "you") if you else (f"The real {name}", f"the real {name}")
        self.be = "are" if you else "is"

    def has(self, lap: int) -> bool:
        return (lap in self.clock.index and np.isfinite(self.clock.at[lap, self.me])
                and (self.you or lap <= self.ctx.last_lap[self.me]))

    def sure(self, lap: int) -> bool:
        """This car's lap is really in the data, not estimated."""
        return self.has(lap) and (self.you or (self.me, lap) in self.rows)

    def boxes(self, d: str, lap: int) -> bool:
        r = self.rows.get((d, lap))
        return r is not None and bool(r.PitInLap)

    def pos(self, lap: int) -> int:
        if self.you and (self.me, lap) in self.rows:
            return int(self.rows[self.me, lap].Position)
        c = self.clock.loc[lap]
        return 1 + int((c < c[self.me]).sum())

    def tyre(self, lap: int, d: str | None = None) -> str | None:
        return _tyre(self.row(d or self.me, lap))

    def row(self, d: str, lap: int):
        """Tyres of a car on this lap. Rivals only count if the lap is really in the data."""
        if not (self.you and d == self.me) and (d, lap) not in self.ctx.rows:
            return None
        return self.rows.get((d, lap))

    def lap_time(self, d: str, lap: int) -> float:
        return float(self.clock.at[lap, d] - self.clock.at[lap - 1, d])

    def crossing(self, d: str, a: int, b: int) -> float:
        """Race time at which this car and d swapped places between laps a and b."""
        x, y = self.clock[self.me], self.clock[d]
        g0, g1 = abs(x[a] - y[a]), abs(x[b] - y[b])
        return float(x[a] + (x[b] - x[a]) * g0 / max(g0 + g1, 1e-6))

    def swaps(self, a: int, b: int) -> dict[str, list[str]]:
        """Who changed places with this car between the ends of laps a and b, and how."""
        x, y = self.clock.loc[a], self.clock.loc[b]
        out = {"lost": [], "won": [], "pitted": [], "retired": []}
        stopped = any(self.boxes(self.me, L) for L in range(a, b + 1))
        # A pass on track is only claimed for a normal lap that is really in the data.
        racing = b == a + 1 and self.ctx.status[b] not in SLOW and not stopped
        for d in x.dropna().index.drop(self.me):
            ahead = x[d] < x[self.me]
            if self.ctx.finished(d) and self.ctx.last_lap[d] < b:
                continue                       # already took the flag, a lap down
            if not np.isfinite(y[d]):
                if ahead and self.ctx.last_lap[d] < b and not self.ctx.finished(d):
                    out["retired"].append(d)
            elif ahead != (y[d] < y[self.me]):
                pits = any(self.boxes(d, L) for L in range(a, b + 1))
                if ahead and pits:
                    out["pitted"].append(d)
                elif racing and not pits:
                    out["won" if ahead else "lost"].append(d)
        return out

    def why(self, winner: str, loser: str, lap: int) -> str:
        """The tyre and pace facts behind an on-track pass."""
        a, b = self.tyre(lap, winner), self.tyre(lap, loser)
        quicker = self.lap_time(loser, lap) - self.lap_time(winner, lap)
        who = "You are" if self.you and winner == self.me else f"{SURNAME.get(winner, winner)} is"
        if quicker > 5:
            slow = self.obj if loser == self.me else SURNAME.get(loser, loser)
            return (f" {slow[0].upper() + slow[1:]} lost {quicker:.0f}s on this lap, and the data "
                    "does not show why.")
        parts = []
        if a and b:
            parts.append(f"on {a} against {b}")
        if quicker >= 0.3:
            parts.append(f"{quicker:.1f}s quicker on this lap")
        return f" {who} {', and '.join(parts)}." if parts else ""


def _stops(me: _Race, other: _Race, first: int, known: list[int]) -> list[tuple]:
    """Captions for every pit stop: the call itself, then where it left the car."""
    out = []
    for L in range(first, me.ctx.n):
        if not (me.has(L) and me.boxes(me.me, L)):
            continue
        both = other.has(L) and other.boxes(me.me, L)
        new = me.rows.get((me.me, L + 1))
        fit = f" for {TYRE[new.Compound]}" if new is not None and new.Compound in TYRE else ""
        t = float(me.clock.at[L, me.me]) - 2
        if both and me.you:
            out.append((t, "both", L, f"You and {other.obj} both pit on this lap. "
                                      f"You go{fit or ' back out'}.", 3))
        elif not both:
            text = f"{me.subj} {'pit' if me.you else 'pits'}{fit}."
            old = other.tyre(L) if other.has(L) else None
            if old:
                text += f" {other.subj} {'stay' if other.you else 'stays'} out on {old}."
            out.append((t, "you" if me.you else "real", L, text, 3))
        # Where the stop left the car: the first lap after it that is in the data.
        seen = [q for q in known if me.sure(q)]
        a, b = max((q for q in seen if q < L), default=0), min((q for q in seen if q > L), default=0)
        if (both and not me.you) or not a or not b or b > L + 3:
            continue
        p0, p1 = me.pos(a), me.pos(b)
        text = f"{me.subj} {me.be} back out in P{p1}"
        if p1 > p0:
            text += f", down from P{p0}."
        elif p1 < p0:
            text += f", up from P{p0}."
        else:
            c = me.clock.loc[b]
            behind = c[c > c[me.me]].min() - c[me.me]
            text += (f". No place lost, because the next car is {behind:.0f}s behind."
                     if behind > 5 else ". No place lost.")
        if other.sure(b):
            gap = float(other.clock.at[b, me.me] - me.clock.at[b, me.me])
            if abs(gap) >= 1:
                text += (f" {me.subj} {me.be} {abs(gap):.0f}s "
                         f"{'ahead of' if gap > 0 else 'behind'} {other.obj}.")
        out.append((float(me.clock.at[b, me.me]), "you" if me.you else "real", b, text, 3))
    return out


def _moves(race: _Race, first: int, known: list[int]) -> list[tuple]:
    """Captions for places won and lost away from this car's own stops."""
    out = []
    for a, b in zip(known, known[1:]):
        if b < first or not (race.sure(a) and race.sure(b)):
            continue
        s = race.swaps(a, b)
        if not any(s.values()):
            continue
        alone = len(s["lost"]) + len(s["won"]) == 1     # room to explain a single pass
        text, rank, when = "", 1, float(race.clock.at[b, race.me])
        for d, pr in (("lost", 3 if race.you else OVERTAKEN), ("won", 2)):
            if not s[d]:
                continue
            rank, one = max(rank, pr), len(s[d]) == 1
            when = min([race.crossing(c, a, b) for c in s[d]] + ([] if alone or d == "lost" else [when]))
            if d == "lost":
                text += f"{_names(s[d])} {'passes' if one else 'pass'} {race.obj}."
                text += race.why(s[d][0], race.me, b) if alone else ""
            else:
                text += f"{race.subj} {'pass' if race.you else 'passes'} {_names(s[d])}."
                text += race.why(race.me, s[d][0], b) if alone else ""
            text += " "
        if rank == 1:
            if s["pitted"]:
                text += f"{_names(s['pitted'])} {'pits' if len(s['pitted']) == 1 else 'pit'}. "
            if s["retired"]:
                text += f"{_names(s['retired'])} {'is' if len(s['retired']) == 1 else 'are'} out. "
        p0, p1 = race.pos(a), race.pos(b)
        text += (f"{race.subj} {race.be} still P{p1}." if p0 == p1 else
                 f"{race.subj} {'drop' if p1 > p0 else 'move up'}{'' if race.you else 's'} "
                 f"from P{p0} to P{p1}.").replace("move ups", "moves up")
        out.append((when, "you" if race.you else "real", b, text, rank))
    return out


def _flags(you: _Race, real: _Race, first: int) -> list[tuple]:
    """Captions for safety cars, red flags and restarts."""
    out, st = [], you.ctx.status
    gap = (real.clock[you.me] - you.clock[you.me])
    since = first - 1
    for L in range(max(2, first), you.ctx.n + 1):
        now, was = int(st[L]), int(st[L - 1])
        t = float(you.clock.at[L - 1, you.me])
        if not np.isfinite(t):
            break
        if now in SLOW and was not in SLOW:
            since = L - 1
        if now in SLOW and now != was and {now, was} != {6, 7}:
            out.append((t, "race", L, {
                4: "Safety car. Everyone slows down and closes up, and nobody may overtake.",
                5: "Red flag. The race stops, and everyone lines up again in order.",
            }.get(now, "Virtual safety car. Everyone has to slow down, so a pit stop costs less "
                       "time than usual."), 2))
        elif was in SLOW and now not in SLOW:
            text = "Racing again."
            closed = gap.loc[since:L - 1].dropna()
            if len(closed) and np.isfinite(gap[L - 1]):
                far = float(closed.abs().max())
                if far - abs(gap[L - 1]) > 3:
                    left = abs(gap[L - 1])
                    text += (f" The slow laps cut the gap between you and {real.obj} from "
                             f"{far:.0f}s to {'almost nothing' if left < 0.5 else f'{left:.1f}s'}.")
            a, b = you.tyre(L), real.tyre(L) if real.has(L) else None
            if a and b and a != b:
                text += (f" You are P{you.pos(L - 1)} on {a}. {real.subj} is "
                         f"P{real.pos(L - 1)} on {b}.")
            out.append((t, "race", L, text, 3))
    return out


def _held(you: _Race, real: _Race, first: int, known: list[int]) -> list[tuple]:
    """The first car that passes the real driver on track but never gets past you."""
    for a, b in zip(known, known[1:]):
        if b < first or not (real.sure(a) and real.sure(b)):
            continue
        for d in real.swaps(a, b)["lost"]:
            behind = (you.clock[d] - you.clock[you.me]).loc[a:].dropna()
            mine, theirs = you.tyre(b), real.tyre(b)
            if len(behind) and (behind > 0).all() and mine and theirs and mine != theirs:
                return [(real.crossing(d, a, b) + 1, "you", b,
                         f"In your race, {SURNAME.get(d, d)} stays behind you. "
                         f"You are on {mine}, not {theirs}.", 3)]
    return []


def _passed_by(real: _Race, first: int, known: list[int]) -> list[tuple[int, str]]:
    """Cars that passed the real driver on track and finished ahead: (lap, driver)."""
    last = {}
    for a, b in zip(known, known[1:]):
        if b >= first and real.sure(a) and real.sure(b):
            s = real.swaps(a, b)
            last.update({d: b for d in s["lost"]})
            for d in s["won"] + s["pitted"] + s["retired"]:
                last.pop(d, None)
    return sorted((L, d) for d, L in last.items())


def _summary(ctx: RaceContext, you: _Race, real: _Race, start: int, split: int | None,
             known: list[int]) -> list[str]:
    """The end card: why the real car lost out, and what the change was really worth."""
    me, n, out = you.me, ctx.n, []
    if split is None:
        return ["You made the same calls as the real team, so the result is the same."]
    passed = _passed_by(real, split, known)
    if passed:
        who, laps = [d for _, d in passed], [L for L, _ in passed]
        when = f"on lap {laps[0]}" if laps[0] == laps[-1] else f"between laps {laps[0]} and {laps[-1]}"
        text = f"{_names(who)} passed {real.obj} on track {when}."
        rows = [(real.row(d, L), real.row(me, L)) for L, d in passed]
        if all(a is not None and b is not None and a.Compound in TYRE and b.Compound in TYRE
               for a, b in rows):
            theirs, own = {a.Compound for a, _ in rows}, {b.Compound for _, b in rows}
            many = (_names(who) if len(who) == 1 else "Both" if len(who) == 2 else
                    f"All {NUMBER.get(len(who), len(who))}")
            were = "was" if len(who) == 1 else "were"
            if all(_better_tyre(a, b) for a, b in rows):
                text += (f" {many} {were} on {TYRE[theirs.pop()]} against {TYRE[own.pop()]}"
                         if len(theirs) == len(own) == 1 and theirs != own
                         else f" {many} had fresher or softer tyres")
                pace = [real.lap_time(me, q) - real.lap_time(d, q) for L, d in passed
                        for q in range(max(2, L - 3), L + 1) if ctx.status[q] == 1
                        and not any(real.boxes(c, z) for c in (me, d) for z in (q - 1, q))]
                quicker = float(np.mean(pace)) if pace else 0.0
                text += f", and lapped {quicker:.1f}s quicker." if quicker >= 0.2 else "."
        out.append(text)

    # Same race, simulated with the real team's stops: is the change really the reason?
    same = PlayableRace(ctx.df, me, start, ctx)
    same.diverged = True
    while not same.finished:
        same.step(same.history_action())
    plain = 1 + sum(bool(t < same.t[me]) for t in same.t.values())
    mine = you.pos(n)
    row = ctx.rows.get((me, n))
    as_real = row is not None and int(row.Position) == plain
    places = lambda k: "1 place" if k == 1 else f"{k} places"
    text = f"With the real team's stops, the simulation {'also ' if mine == plain else ''}gives P{plain}"
    if mine == plain:
        text += (f", not the real P{int(row.Position)}. So this result is not proof that the "
                 "strategy worked." if row is not None and not as_real else
                 ". So this strategy made no difference to the position.")
    else:
        text += ", the same as the real race. " if as_real else ". "
        text += f"So this strategy {'was worth' if mine < plain else 'cost'} {places(abs(plain - mine))}."
        if row is not None and not as_real:
            text += f" The real result was P{int(row.Position)}, so treat that as a rough guide."
    return out + [text]


def explain(ctx: RaceContext, counter: pd.DataFrame, driver: str, start: int,
            first: int) -> tuple[list[dict], list[str]]:
    """Captions for the replay (time, who, lap, text) and lines for the end card."""
    clock = ctx.full
    real = _Race(ctx, driver, clock, ctx.rows, you=False)

    laps = (counter[counter.LapNumber >= start]
            .pivot_table(index="LapNumber", columns="Driver", values="LapTime", aggfunc="first")
            .reindex(index=range(start, ctx.n + 1), columns=clock.columns))
    sim = clock.copy()
    sim.loc[start:] = (laps.cumsum(skipna=False) + clock.loc[start - 1]).to_numpy()
    for d in sim.columns.drop(driver):              # cars a lap down still count
        flag = ctx.last_lap[d]
        if flag < ctx.n and ctx.finished(d):
            sim.loc[flag + 1:, d] = clock.loc[flag + 1:, d] + sim.at[flag, d] - clock.at[flag, d]
    rows = {(r.Driver, int(r.LapNumber)): r for r in counter.itertuples(index=False)}
    you = _Race(ctx, driver, sim, rows, you=True)

    # Laps where most cars are missing are estimates, so places are not read from them.
    share = pd.Series({L: np.mean([(d, L) in ctx.rows for d, z in ctx.last_lap.items() if z >= L])
                       for L in range(1, ctx.n + 1)})
    known = [int(L) for L in share.index[share >= 0.8]]

    apart = (sim[driver] - clock[driver]).loc[start:].abs() > 0.05
    split = next((L for L in range(start, ctx.n + 1)
                  if you.boxes(driver, L) != real.boxes(driver, L) or apart[L]), None)

    begin = f"You and {real.obj} start level"
    begin += f", in P{real.pos(first)} on {real.tyre(first)}." if real.tyre(first) else "."
    begin += (f" Your race changes on lap {split}." if split else " You make the same calls.")
    events = [(float(clock.at[first, driver]), "both", first, begin, 3)]
    if split:
        events += _stops(you, real, start, known) + _stops(real, you, start, known)
        events += _moves(you, split, known) + _moves(real, split, known)
        events += _held(you, real, split, known)
        gap = (clock[driver] - sim[driver]).loc[split:].dropna()
        behind = gap.index[gap <= 0]
        if len(behind) and gap.min() < -1 and gap.iloc[-1] > 1:
            L = int(behind[-1]) + 1
            events.append((float(sim.at[L, driver]), "you", L,
                           f"You are now ahead of {real.obj} on the road.", 2))
    events += _flags(you, real, first + 1)
    if real.ctx.last_lap[driver] < ctx.n and not ctx.finished(driver):
        L = ctx.last_lap[driver]
        events.append((float(clock.at[L, driver]), "real", L,
                       f"{real.subj} is out of the race. You carry on.", 3))

    # One caption at a time: later ones wait their turn, minor ones give way.
    out, end = [], float(sim.at[ctx.n, driver])
    for t, who, lap, text, rank in sorted(events, key=lambda e: (e[0], -e[4])):
        if out:
            wait = out[-1]["t"] + SPACING - t
            if wait > 0 and (rank == 1 or wait > 60):
                continue
            t += max(0.0, wait)
        if t < end - 2:
            out.append({"t": t, "who": who, "lap": lap, "text": text, "key": rank == OVERTAKEN})
    return out, _summary(ctx, you, real, start, split, known)
