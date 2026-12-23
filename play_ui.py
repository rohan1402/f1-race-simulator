"""Pit Wall mode: play a real race one decision at a time."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.engine import list_races, load_race
from simulator.playable import STAY, PlayableRace, RaceContext

DOT = {"SOFT": "🔴", "MEDIUM": "🟡", "HARD": "⚪", "INTER": "🟢", "WET": "🔵"}
FLAG = {1: ("🟢 Green flag", "#12351f"), 2: ("🟡 Yellow flag", "#4a3d00"),
        4: ("🚨 Safety car: stops are cheaper, nobody can overtake", "#5a3a00"),
        5: ("🔴 Red flag", "#5a0000"),
        6: ("🟠 Virtual safety car: stops are cheaper", "#5a3a00"),
        7: ("🟠 Virtual safety car ending", "#5a3a00")}
SCENARIOS = {
    "🏆 Hamilton, Abu Dhabi 2021: safety car, 6 laps left":
        ("2021 Abu Dhabi Grand Prix", "HAM", 53),
    "🇮🇹 Sainz, Monza 2023: hold off the Red Bulls":
        ("2023 Italian Grand Prix", "SAI", 15),
    "🇧🇷 Hamilton, Brazil 2022: chase down Russell":
        ("2022 Brazilian Grand Prix", "HAM", 25),
}


@st.cache_resource(show_spinner=False)
def race_context(race_key: str) -> RaceContext:
    return RaceContext(load_race(race_key))


def _start(race_key: str, driver: str, lap: int) -> None:
    ctx = race_context(race_key)
    st.session_state.play = PlayableRace(ctx.df, driver, lap, ctx)
    st.session_state.play_key = race_key


def _advance(action: str, laps: int = 1) -> None:
    race = st.session_state.play
    status = race.next_status()
    race.step(action)
    for _ in range(laps - 1):          # stop early when conditions change
        if race.finished or race.next_status() != status:
            break
        race.step(STAY)


def _quit() -> None:
    st.session_state.play = None


def _picker() -> None:
    st.markdown("## 🎮 Pit Wall")
    st.markdown("You make the calls. Pick a moment in a real race, then decide each lap: "
                "**stay out or box**. The race moves on from your decision.")
    for label, args in SCENARIOS.items():
        st.button(label, on_click=_start, args=args, use_container_width=True)
    with st.expander("Or choose any race, driver and lap"):
        key = st.selectbox("Race", list_races())
        ctx = race_context(key)
        order = (ctx.df.sort_values("LapNumber").groupby("Driver").last()
                 .sort_values("Position").index.tolist())
        driver = st.selectbox("Driver", order)
        hi = min(ctx.n - 3, ctx.last_lap[driver])
        if hi <= 3:
            st.warning(f"{driver} retired too early to play.")
            return
        lap = st.slider("Take over from lap", 3, hi, max(3, hi // 2))
        st.button("Start", type="primary", on_click=_start, args=(key, driver, lap))


def _tower(race: PlayableRace, s: pd.DataFrame, i: int) -> None:
    lo = max(0, min(i - 3, len(s) - 7))
    view = s.iloc[lo:lo + 7]
    mine = float(s.GapToLeader[i])
    st.dataframe(pd.DataFrame({
        "Pos": [f"P{p}" for p in view.Position],
        "Driver": [f"▶ {d}" if d == race.driver else d for d in view.Driver],
        "To you": ["" if d == race.driver else f"{g - mine:+.1f}s"
                   for d, g in zip(view.Driver, view.GapToLeader)],
        "Tyre": [f"{DOT.get(c, '')} {c.title()}, {a} laps"
                 for c, a in zip(view.Compound, view.TyreLife)],
    }), hide_index=True, use_container_width=True)


def _chart(race: PlayableRace) -> go.Figure:
    base, sim = race.result()
    fig = go.Figure()
    for df, name, color, dash in ((base, "Real race", "#888", "dot"),
                                  (sim, "Your race", "#00d2ff", "solid")):
        d = df[(df.Driver == race.driver) & (df.LapNumber >= race.start - 5)].sort_values("LapNumber")
        fig.add_trace(go.Scatter(x=d.LapNumber, y=d.Position, name=name, mode="lines+markers",
                                 line=dict(color=color, width=3, dash=dash, shape="hv")))
    fig.update_layout(template="plotly_dark", height=260, paper_bgcolor="#0e0e0e",
                      plot_bgcolor="#141414", margin=dict(l=40, r=10, t=30, b=40),
                      legend=dict(orientation="h", y=1.15), xaxis_title="Lap",
                      yaxis=dict(title="Position", autorange="reversed", dtick=1, tickprefix="P"))
    return fig


def render(replay) -> None:
    race = st.session_state.get("play")
    if race is None:
        return _picker()
    n, me = race.ctx.n, race.driver
    s = race.standings()
    i = int(s.index[s.Driver == me][0])
    pos, gap = i + 1, float(s.GapToLeader[i])

    if race.finished:
        real = race.df[race.df.Driver == me].sort_values("LapNumber").iloc[-1]
        rp = int(real.Position)
        retired = not race.ctx.finished(me)
        was = f"retired on lap {race.ctx.last_lap[me]}" if retired else f"P{rp}"
        head = ("You won the race! 🏆" if pos == 1 else f"You finished P{pos}")
        if race.broke_tyre_rule:
            head = f"Disqualified from P{pos}: a dry race needs two tyre types"
        elif not race.diverged:
            head += ". You made the same calls as the real team"
        st.markdown(f"<div class='result-banner'><h3>{me}: {head}</h3>"
                    f"<p>Real result: <b>{was}</b> &nbsp;→&nbsp; Yours: <b>{'DSQ' if race.broke_tyre_rule else f'P{pos}'}</b></p></div>",
                    unsafe_allow_html=True)
        calls = "  |  ".join(f"Lap {L}: {t}" for L, t in race.log) or "You never boxed"
        st.caption(f"Your calls: {calls}")
        a, b = st.columns(2)
        a.button("🔁 Replay this moment", type="primary", use_container_width=True,
                 on_click=_start, args=(st.session_state.play_key, me, race.start))
        b.button("New race", on_click=_quit, use_container_width=True)
        st.plotly_chart(_chart(race), use_container_width=True)
        replay(race.result()[1], me, race.start, st.session_state.play_key)
        return

    st.markdown(f"### {st.session_state.play_key}: you are {me}")
    text, color = FLAG.get(race.next_status(), FLAG[1])
    st.markdown(f"<div style='background:{color};border-radius:8px;padding:10px 16px;"
                f"font-weight:700'>Lap {race.lap + 1} of {n} &nbsp; {text}</div>",
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Position", f"P{pos}")
    b.metric("Gap to leader", "Leading" if pos == 1 else f"+{gap:.1f}s")
    c.metric("Tyres", f"{DOT.get(race.compound, '')} {race.compound.title()}, {race.age} laps")

    options = race.ctx.compounds_at(race.lap + 1) if race.lap + 1 < n else []
    cols = st.columns(2)
    cols[0].button("➡️ Stay out", on_click=_advance, args=(STAY,),
                   use_container_width=True, type="primary")
    cols[1].button("⏩ Stay out, 5 laps", on_click=_advance, args=(STAY, 5),
                   use_container_width=True)
    if options:
        for col, comp in zip(st.columns(len(options)), options):
            col.button(f"{DOT[comp]} Box: {comp.title()}", on_click=_advance, args=(comp,),
                       use_container_width=True, key=f"box_{comp}")
    elif race.lap + 1 < n:
        st.caption("The field is on wet-weather tyres, so dry tyres are not offered here.")
    if race.broke_tyre_rule:
        st.caption("⚠️ You still need to fit a second tyre type before the finish.")
    _tower(race, s, i)
    if race.records:
        st.plotly_chart(_chart(race), use_container_width=True)
    with st.expander("How this works"):
        c = race.ctx
        st.markdown(
            f"Tyre wear and pit cost are measured from this race. A normal stop here costs about "
            f"**{c.pit_in + c.pit_out:.0f}s**. To pass, you need to be close and about "
            f"**{c.pass_need:.1f}s a lap** quicker, and rivals need the same to pass you. "
            "Rivals follow their real strategy and do not change it in response to you.")
    st.button("Quit race", on_click=_quit)
