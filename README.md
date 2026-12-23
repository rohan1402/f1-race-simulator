# 🏎 F1 Race Rewind

**Change one pit stop. Watch the race again.** A what-if F1 strategy simulator: the race freezes at a famous decision and asks you what to do. Your answer runs on from that same moment, in 3D on the real circuit, with the real race driving alongside you as a ghost car.

Live Demo: https://f1-race-simulator-adv-programming.streamlit.app/
---

## What Problem Does It Solve?

F1 race strategy is one of the most debated topics in motorsport. After every race, fans and analysts ask: *"What if Hamilton had pitted under the Safety Car?"* or *"What if Leclerc had stayed out on harder tyres?"*

There is no tool that lets you actually simulate those decisions and see a lap-by-lap outcome. F1 Race Rewind fills that gap — it takes real historical race data, lets you fork the strategy at any lap, and simulates the rest of the race using a machine learning model trained on real F1 telemetry.

---

## How the Engine Works

The race moves one lap at a time from your decision to the flag.

- **Tyres and pit stops** are measured inside each race, with driver and lap effects removed.
- **Safety cars** close the field up, and nobody overtakes, so cars that go by while you are in the pits stay ahead. A **red flag** (Monaco 2022) stops the race and lines everyone up again.
- **Overtaking** is one car per lap, from within 1.5s, and needs a pace advantage measured from the real passes in that race: about 0.8s a lap at Las Vegas, 3.4s at Monaco. Rivals follow their real race and pass you by the same rule.
- **Two dry compounds** are required in a dry race, as in the real rules.

Backtest on 51 real green-flag stops, predicting total time over 11 laps: mean error **3.5s**, against 4.9s for the first engine. The tested driver is held out of the fit; field pace comes from the other cars on the same laps. Most stops are from Monza and Brazil. Run it with `python scripts/backtest.py`.

Overtaking check: with every driver's real pit stops kept, the engine makes **1.42** on-track passes per run, against **1.28** in the real races, and finishes **1.0** places from the real result on average. Run it with `python scripts/check_passing.py`.

---

## Who Is It For?

- F1 fans who want to explore "what-if" scenarios from famous races
- Students or analysts studying race strategy
- Anyone curious about how a single pit stop decision can swing a championship

---

## Demo Scenario

**Abu Dhabi 2021 — the controversial finale.**
Hamilton led on old Hard tyres when the Safety Car deployed on lap 52. Verstappen pitted for fresh Softs and won the championship on the last lap.

> Pick **Abu Dhabi 2021** at the bottom of the first screen, then **Softs**. You finish P1, not P2. The app calls this "a rough guide only", because with the real team's stops the simulator also gives P1.

---

## Setup & Installation

**Requirements:** Python 3.10+

### 1. Clone the repo

```bash
git clone https://github.com/rohan1402/f1-race-simulator.git
cd f1-race-simulator
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501** in your browser. No login, no API key, no internet connection required.

---

## How to Use

### 1. Answer the question
The app opens on a real race, frozen at the start of the lap where the decision was made. Four famous calls are along the bottom:

| Call | You are | The question |
|---|---|---|
| São Paulo 2022 | Perez, lap 53 | Everyone slows down. Do you pit? |
| Abu Dhabi 2021 | Hamilton, lap 53 | Six laps from the title. Do you pit? |
| Las Vegas 2023 | Leclerc, lap 27 | Nearly new tyres. Do you pit? |
| Monza 2023 | Sainz, lap 17 | You just lost the lead. Do you pit? |

Pick softs, mediums or hards. Or **Stay out**, and it asks again a lap later.

### 2. Watch your race
The same scene starts moving. The see-through car is the same driver in the real race. **Pit again** freezes the race for another stop, and **Skip to the result** jumps to the flag.

### 3. Read the result
- **Where you finish**, against the real result, and why the real car lost places
- **Position on every lap**, you and the real car, with the tyres underneath
- **How far to trust it.** The race is also run with the real team's stops: if that does not match the real result, the app says so. It also compares how long your tyres must last with the longest anyone ran them.
- **Was there a better lap to pit?** A grid of laps and tyres. Pick any box to watch that race.

### 4. Any other race
**Any other race**, or **Change the call** on a result, opens the pit wall: choose any of the 6 races and any driver, drag the pit stops along the race, and change, add or remove stops. **Ask me every lap instead** goes back to deciding one lap at a time.

---

## Features

### 3D Race Replay
Every race plays as a 3D replay on the real circuit layout (from FastF1 telemetry). Your car has a blue label. The see-through car is the same driver in the real race, on the same clock, so the gap between them is what your decision changed.

A commentary bar under the video explains each key moment as it plays: pit stops, safety cars, and who passed whom, with the tyres and pace behind each pass. Every caption comes from the lap data, and when the data does not show a reason, the caption says so.

The replay keeps track of the real car however far apart you get:

| Gap | What you see |
|---|---|
| Under 2s | Both cars from behind yours |
| 2 to 8s | The camera pulls back to fit both |
| Over 8s | A second camera follows the real car, and an arrow points to it |
| Real car retired | The camera stays with you |

The mini-map, timing tower and gap timeline always show both. You can switch to a chase, TV or helicopter camera, play at 2×, 4× or 12×, and jump to key moments. three.js is bundled in `assets/`, so the replay works offline.

### ML-Powered Lap Time Prediction
The app now uses `simulator/playable.py`: field pace, a driver offset, and tyre and pit effects fitted within each race. The first version used a gradient-boosted model (`simulator/engine.py`, kept for the backtest), which turned out to be almost insensitive to tyre compound. All other drivers follow their exact historical strategies — only the chosen driver's path changes.

### 6 Demo Races
Curated races that each showcase a different strategic scenario — from safety car pile-ups (Abu Dhabi 2021, Brazil 2022) to tight street circuits (Monaco 2022) to high-speed tracks where tyre degradation dominates (Monza 2023).

---

## Limitations & Assumptions

- **Field drivers follow history.** Only the selected driver's strategy changes. All other drivers continue their actual historical strategies regardless of how the simulated driver moves around them. Real-world reactive strategy (e.g., a team pitting in reaction to the simulated driver) is not modelled.
- **Some rules are hand-set, not learned,** such as how much cheaper a stop is under a safety car. Overtaking is matched to real pass counts on average, so a single race can still differ. Tyre wear is linear, so very long stints look better than they should.
- **Gap-to-leader is cumulative.** Positions are determined by total elapsed time from lap 1. Sector-level passing is not simulated.
- **Positions within a lap are estimated.** The data has one time per car per lap, so gaps are exact at the line and estimated in between. The scenery is illustrative.
- **Monaco's red flag is approximate.** The data does not say how long the race was stopped, so the replay uses a short stop and keeps the running order.
- **Wet races are rougher.** Monaco 2022 and Hockenheim 2019 had a drying track, which the tyre model does not capture. The app says so on their results.
- **6 races available.** The simulator is built around pre-loaded demo races. Adding new races requires running the data pipeline.
- **No multiplayer / authentication.** The app runs locally for a single user. There are no user accounts, roles, or login requirements.

---

## Project Structure

```
app.py                    # Starts the app and passes questions and answers between page and engine
moments.py                # Works out the answers: each race, your run, the better-lap grid
replay3d.py               # Prepares race data for the 3D replay
commentary.py             # Writes the replay's captions and the reasons on the result page
play_ui.py                # Earlier Play mode screen, no longer used
assets/
  app.html, app.css, app.js   # The screens: question, result and pit wall
  replay3d.html           # 3D replay page
  three.min.js            # three.js r128 (MIT licence)
simulator/
  playable.py             # Lap-by-lap playable engine
  engine.py               # First engine (used by the backtest)
models/
  train.py                # Model training pipeline
  inference.py            # Lap time + pit probability predictions
  feature_engineering.py  # Feature construction
  compound_rules.py       # Tyre compound strategy rules
  laptime_model.pkl        # Trained lap time model
  pit_model.pkl            # Trained pit probability model
  encoders.pkl             # Label encoders
data/
  demo/                   # Pre-built race parquet files (6 races)
  tracks/                 # Circuit outlines — 300-point GPS paths (JSON)
scripts/
  backtest.py             # Checks tyre and pit stop predictions
  check_passing.py        # Checks overtaking against the real races
  extract_tracks.py       # One-time: FastF1 telemetry → track JSON
pipeline.py               # End-to-end data collection + training pipeline
requirements.txt          # Python dependencies
```

---

## Races Available

| Race | Season | Circuit | Key Scenario |
|------|--------|---------|--------------|
| Abu Dhabi Grand Prix | 2021 | Yas Marina | Safety car strategy swing |
| Monaco Grand Prix | 2022 | Monte Carlo | Undercut on a street circuit |
| Italian Grand Prix | 2023 | Monza | Tyre degradation at high speed |
| German Grand Prix | 2019 | Hockenheim | Wet weather compound choice |
| Las Vegas Grand Prix | 2023 | Las Vegas Strip | Aggressive early pit strategy |
| Brazilian Grand Prix | 2022 | Interlagos | Safety car pit window |
