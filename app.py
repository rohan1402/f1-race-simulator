"""
Race Rewind: change one pit stop, watch the race again.

The screens live in assets/app.html, app.css and app.js and fill the whole window.
They ask one question at a time (for example "Perez pits on lap 53 for softs"), and
moments.py works out the answer with the race engine.

Run:
    streamlit run app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import moments
import replay3d

st.set_page_config(page_title="Race Rewind", layout="wide", initial_sidebar_state="collapsed")

# The screens cover the window, so hide Streamlit's own bar. Without the second rule,
# Streamlit fades the page while an answer is being worked out.
st.html("""<style>
  [data-testid="stHeader"], [data-testid="stToolbar"] { display: none; }
  [data-stale="true"] { opacity: 1 !important; transition: none !important; }
</style>""")


@st.cache_resource(show_spinner=False)
def screens():
    read = lambda name: (ROOT / "assets" / name).read_text(encoding="utf-8")
    js = read("app.js").replace('/*PAGE*/ ""', json.dumps(replay3d.page()), 1)
    return st.components.v2.component("race_rewind", html=read("app.html"), css=read("app.css"), js=js)


state = st.session_state.get("screens")
want = state.get("want") if state else None
screens()(key="screens", on_want_change=lambda: None,
          data={"boot": moments.boot(), "reply": moments.answer(want) if want else None})
