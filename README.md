# 🏎 F1 Race Rewind

**Change one pit stop. Watch the race again.**

The race freezes at a famous decision and asks what you would do. Your answer runs on from that exact lap, in 3D on the real circuit, with the real race driving alongside you as a see-through ghost car.

**[Open the live app](https://f1-race-simulator-adv-programming.streamlit.app/)** (if it says it has gone to sleep, click the button to wake it and wait about a minute)

![The opening screen: São Paulo 2022, lap 53. Everyone slows down. Do you pit?](docs/question.jpg)

---

## What Problem Does It Solve?

After every F1 race, fans and analysts argue about strategy: *"What if Hamilton had pitted under the safety car?"* It is easy to argue and hard to check, because the race only happened once.

F1 Race Rewind lets you check. It rebuilds a real race from its lap times, lets you change one driver's pit stops, runs the race again from that lap, and shows what changed, why, and how far to trust the answer.

## Who Is It For?

- F1 fans who want to replay the calls people still argue about
- Students and analysts studying race strategy
- Anyone curious how much a single pit stop can change

---

## Try This First

**São Paulo 2022, lap 53.** The virtual safety car is out, so a pit stop costs about 12 seconds instead of 22. You are Perez, in 4th, on medium tyres. The real team stayed out.

1. Open the app and click **Softs**.
2. Watch the replay. Between laps 63 and 67, four cars on softs pass the real Perez.
3. You finish **4th**. The real Perez finished **7th**.

The app calls this "Strong evidence": with the real team's stops the simulator also gives 7th, and another driver made softs last longer than you need to.

### The four famous calls

| Call | You are | The question | On softs you finish | Really finished | The app's own verdict |
|---|---|---|---|---|---|
| São Paulo 2022 | Perez, lap 53 | Everyone slows down. Do you pit? | **4th** | 7th | Strong evidence |
| Abu Dhabi 2021 | Hamilton, lap 53 | Six laps from the title. Do you pit? | **1st** | 2nd | A rough guide only |
| Las Vegas 2023 | Leclerc, lap 27 | Nearly new tyres. Do you pit? | **1st** | 2nd | Mostly a guess |
| Monza 2023 | Sainz, lap 17 | You just lost the lead. Do you pit? | **2nd** | 3rd | A rough guide only |

Abu Dhabi is only a rough guide because the simulator has Hamilton winning even with the real team's stops. It does not reproduce Verstappen's last-lap pass.

---

## How to Use

### 1. Answer the question

The app opens on a real race, frozen at the start of the lap where the decision was made. Pick softs, mediums or hards. Or pick **Stay out**, and it asks again a lap later. The famous calls are along the bottom.

### 2. Watch your race

The same scene starts moving. **Pit again** freezes the race for another stop. **Skip to the result** jumps to the flag.

![The replay on lap 63: Sainz passes the real Perez, and the caption explains why](docs/replay.jpg)

### 3. Read the result

- **Where you finish**, against the real result, and why the real car lost places
- **Position on every lap** for you and the real car, with the tyres underneath
- **How far to trust it**, with the reasons
- **Was there a better lap to pit?** A grid of laps and tyres. Click any box to watch that race.
- **The finishing order**

![The result: you finish 4th, not 7th, with a position chart and the evidence](docs/result.jpg)

### 4. Try any other race

**Any other race**, or **Change the call** on a result, opens the pit wall. Choose any of the 6 races and any driver who ran at least 8 laps. Drag the white markers to move pit stops, and add, change or remove stops. Then **Run the race**, or choose **Ask me every lap instead** to decide one lap at a time.

![The pit wall: choose a driver and race, then drag the pit stops](docs/pit-wall.jpg)

---

## Features

### 3D replay with a ghost car

Every race plays on the real circuit layout, taken from F1 telemetry. Your car has a blue label. The see-through car is the same driver in the real race, on the same clock, so the gap between them is what your decision changed.

The replay keeps track of the real car however far apart you get:

| Gap | What you see |
|---|---|
| Under 2s | Both cars, from behind yours |
| 2 to 8s | The camera pulls back to fit both |
| Over 8s | A second camera follows the real car, and an arrow points to it |
| Real car retired | The camera stays with you |

You can also switch to a chase, TV or helicopter camera, play at 2×, 4× or 12×, and jump to the key moments.

### Captions that explain the race

A caption under the replay explains each key moment as it happens: pit stops, safety cars, and who passed whom, with the tyres and pace behind each pass. Every caption comes from the lap data. When the data does not show a reason, the caption says so.

### Results that say how far to trust them

Each run is checked in two ways. The race is also run with the real team's stops, to see if the simulator gets the real result. And the laps your tyres must last are compared with the longest anyone managed in that race. The verdict is "Strong evidence", "A rough guide only" or "Mostly a guess".

---

## How the Engine Works

The race moves one lap at a time from your decision to the flag.

- **Your pace** each lap is the pace of the field, plus how quick your driver was compared with it, plus the effect of your tyres.
- **Tyre wear and pit stop cost** are measured from the same race. When a race has little data on a tyre, the average of all six races fills in.
- **Safety cars** close the field up and nobody overtakes, so cars that go by while you are in the pits stay ahead. A **red flag** (Monaco 2022) stops the race and lines everyone up again.
- **Overtaking** is one car per lap, from within 1.5s, and needs a pace advantage measured from the real passes in that race: about 0.8s a lap at Las Vegas, 3.4s at Monaco.
- **Rivals** follow their real race, and pass you by the same rule.
- **Two types of dry tyre** are required in a dry race, as in the real rules. Use only one and you are disqualified.

### How accurate is it?

| Check | Result | Run it yourself |
|---|---|---|
| Total time over the 11 laps around 51 real pit stops | Wrong by **3.5s** on average (4.9s for our first engine) | `python scripts/backtest.py` |
| On-track passes per run, with the real pit stops kept | **1.42**, against 1.28 in the real races | `python scripts/check_passing.py` |
| Finishing position, with the real pit stops kept | **1.0** place from the real result on average | `python scripts/check_passing.py` |

In the pit stop check, the tested driver is left out when tyre wear and pit cost are measured. 48 of the 51 stops are from Monza and São Paulo.

### The first version: machine learning

The first engine (`simulator/engine.py`) used two LightGBM models trained on 133,496 laps from 2018 to 2023. We kept the 2024 season (26,362 laps) out of the training data and tested on it. The same season was also used to decide when to stop training, so it is not a fully independent test:

| Model | Result on 2024 |
|---|---|
| Lap time | Wrong by 1.51s per lap on average |
| Pit or stay out | ROC AUC 0.95 (1.0 is perfect, 0.5 is guessing) |

But the lap time model hardly noticed the type of tyre: swapping softs for hards changed its answer by about 0.02s a lap. A pit stop simulator can't work without that difference. So the app now uses the engine described above. The models are still in the repo, and the pit stop check compares the two engines.

---

## Races Available

| Race | Laps | Drivers to choose | Winner | What makes it interesting |
|---|---|---|---|---|
| São Paulo 2022 | 71 | 18 | Russell | A late safety car makes a stop cheap |
| Abu Dhabi 2021 | 58 | 19 | Verstappen | The safety car that decided the title |
| Las Vegas 2023 | 50 | 19 | Verstappen | A mid-race safety car, and lots of overtaking |
| Monza 2023 | 51 | 19 | Verstappen | No safety car, so it is all tyres and timing |
| Monaco 2022 | 64 | 20 | Perez | A wet start, a red flag, and almost no overtaking |
| Hockenheim 2019 | 64 | 19 | Verstappen | Rain and several safety cars |

---

## Setup & Installation

You need **Python 3.11 or newer**.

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

### 3. Install the packages

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**. There is no login and no API key, and once the packages are installed it works without internet. A laptop-size window looks best; narrow windows get a phone layout.

### Retraining the first version's models (optional)

The app does not need this. The training laps are not in the repo, so download them first. This needs internet and takes a long time, because the F1 data service limits how fast you can download.

```bash
python pipeline.py
python models/train.py
```

---

## Limitations & Assumptions

- **Rivals do not react.** Only your driver's strategy changes. In a real race, another team might pit in response to you.
- **Some rules are set by hand,** such as a stop costing 55% as much under a safety car.
- **Overtaking is matched on average.** One particular race can still differ from what really happened.
- **Tyre wear is a straight line,** so very long runs on one set look better than they should.
- **Positions within a lap are estimated.** The data has one time per car per lap, so gaps are exact at the finish line and estimated in between. The scenery is illustrative.
- **Wet races are rougher.** Monaco 2022 and Hockenheim 2019 had a drying track, which the tyre model does not capture. The app says so on their results.
- **Monaco's red flag is approximate.** The data does not say how long the race was stopped, so the replay uses a short stop and keeps the running order.
- **Six races.** Adding another means preparing its lap data and circuit outline first.
- **No accounts.** Nothing you do in the app is saved.

---

## Project Structure

```
app.py                      # Starts the app and passes questions and answers between page and engine
moments.py                  # Works out the answers: each race, your run, the better-lap grid
replay3d.py                 # Prepares race data for the 3D replay
commentary.py               # Writes the captions and the reasons on the result page
play_ui.py                  # Earlier Play mode screen, no longer used
assets/
  app.html, app.css, app.js # The screens: question, result and pit wall
  replay3d.html             # The 3D replay
  three.min.js              # three.js r128 (MIT licence), bundled so it works offline
simulator/
  playable.py               # The race engine the app uses
  engine.py                 # First engine, and the race data loader
models/                     # The first version's machine learning models
  train.py                  # Trains both models
  inference.py              # Lap time and pit predictions
  feature_engineering.py    # Prepares the model inputs
  compound_rules.py         # Tyre choice rules
  *.pkl                     # The trained models
  training_report.txt       # Their test results
data/
  demo/                     # Lap data for the 6 races
  tracks/                   # Circuit outlines
scripts/
  backtest.py               # Checks tyre wear and pit stop cost against real stops
  check_passing.py          # Checks overtaking against the real races
  extract_tracks.py         # Makes the circuit outlines from telemetry
pipeline.py                 # Downloads and cleans the lap data
docs/                       # Pictures used in this README
requirements.txt            # Python packages
```

**Data:** lap times and telemetry come from [FastF1](https://github.com/theOehrly/Fast-F1). **Built with** Python, Streamlit, pandas, NumPy, LightGBM and three.js.

The live app updates itself whenever `main` changes on GitHub.
