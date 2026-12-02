# PitWindow

**5-lap tyre-pace forecasting and pit-lap recommendation for Formula 1.**

Given a driver's current lap, tyre state, telemetry summary and track conditions, the system forecasts the next 5 laps of *fuel-corrected* race pace, then uses that forecast in a simple pit-loss simulator to recommend the best lap to pit.

> Working title. The Python package is currently named `pitwall`.

---

## Contents
1. [How it works](#how-it-works)
2. [Project status](#project-status)
3. [Quick start](#quick-start)
4. [Repository layout](#repository-layout)
5. [Part 1 - data, baselines, decision layer](#part-1---data-baselines-decision-layer)
6. [Part 2 - NumPy network and sequence model](#part-2---numpy-network-and-sequence-model)
7. [Evaluation protocol](#evaluation-protocol)
8. [Verification status](#verification-status)
9. [Assumptions and limitations](#assumptions-and-limitations)
10. [Data source and credits](#data-source-and-credits)

---

## How it works

```
FastF1 laps + weather (+ optional car telemetry)
        |
        v
  ingest.py     one tidy row per lap, weather matched to each lap
        |
        v
  clean.py      drop pit / SC / yellow / wet / outlier laps, remove fuel effect  -> pace_fc
        |
        v
  features.py   tyre state, pace history, conditions  ->  5 targets: y_1 ... y_5
        |
        v
  splits.py     whole races to train / val / test   (splits.json = shared contract)
        |
        +--> models.py       persistence, Ridge, XGBoost            (Part 1)
        +--> neural.py       NumPy MLP, Temporal 1D-CNN              (Part 2)
        |
        v
  evaluate.py   MAE per lap ahead, cumulative 5-lap error, breakdowns
        |
        v
  strategy.py   forecast -> time lost on worn tyres vs pit-lane loss
                -> optimal pit lap, pit window, payback lap, chart
```

### The prediction problem
For a driver who has just completed lap *t* in a stint:

* **pace_fc** is lap time with the fuel-burn effect removed: `lap_time - 0.03 s/kg * fuel_kg`, with fuel burning linearly from 110 kg. What remains is mostly tyre wear, track evolution and noise.
* **pace_ref** is the mean of the last 3 fuel-corrected laps (a smoothed "current pace").
* **Targets** are `y_h = pace_fc(t+h) - pace_ref(t)` for h = 1..5, using only laps in the **same stint**, so a pit stop never leaks into a target.

Predicting a *change relative to current pace* instead of an absolute lap time removes the track, car and driver level (an 80 s lap versus a 100 s lap), so the model has to learn wear rather than circuit identity. A forecast in seconds is `pace_ref + y_hat`, and the error in seconds is identical in both spaces.

### The pit decision
The simulator compares total remaining race time for boxing at the end of each lap *k*:

```
T(k) = sum(worn[1..k])  +  pit_loss  +  sum(fresh[1..n-k])
```

* `worn` is the stay-out pace: the model's 5-lap forecast, then its fitted slope continued in a straight line (never allowed to improve).
* `fresh` is pace on a new set: a starting pace taken from the first laps of the current stint, plus a per-compound wear rate learned from training data.
* `pit_loss` is the track-specific time lost in the pit lane, measured from the data (typically 18-26 s) with a 22 s fallback. It already includes the slow in-lap and out-lap, so those two laps are counted as ordinary laps on the tyres they are driven on.

The outputs are the optimal pit lap, the **pit window** (all laps within 1 s of the optimum), and the **payback lap** (when cumulative time lost on worn tyres exceeds the pit loss). If the optimum falls beyond the 5-lap forecast, the recommendation is `STAY OUT` with the projected lap, flagged as extrapolated.

---

## Project status

| Area | Owner | Status |
|---|---|---|
| FastF1 ingestion, cleaning, fuel correction, weather alignment, splits | Person 1 | Built |
| Ridge and XGBoost baselines, error analysis | Person 1 | Built |
| Pit-wall decision layer and pit-window chart | Person 1 | Built |
| NumPy neural-network library and gradient-check tests | Person 2 | Built |
| NumPy MLP training and validation selection | Person 2 | Built |
| Temporal 1D-CNN extension and model comparison | Person 2 | Built |

---

## Quick start

### Google Colab (recommended)
1. Upload `pitwall_colab.ipynb` (File > Upload notebook).
2. Run all cells. The first run uses **synthetic** races to check the setup (about a minute).
3. In the Settings cell set `USE_REAL_DATA = True` and run from there down. The first real download is slow; later runs reuse the FastF1 cache.

The notebook writes the package to disk itself, so nothing needs pasting. If pip asks for a runtime restart after installing FastF1, restart and run all again.

### Local
```bash
pip install -r requirements.txt        # Python 3.10+

python -m pitwall demo                       # whole pipeline on synthetic races, no network
python -m pitwall ingest --years 2023 2024   # real data via FastF1  (--telemetry adds car data, slower)
python -m pitwall build                      # clean -> features -> race split
python -m pitwall train                      # baselines + error analysis on test races
python -m pitwall recommend --race 2024_05 --driver VER --lap 28

python -m unittest discover -s tests         # test-suite (stdlib unittest; pytest also works)
```
Use `--root PATH` before the subcommand to change where outputs go (default `artifacts/`).

### First thing to check on real data
Open `artifacts/filter_report.csv` and `artifacts/pit_loss.csv`. A sensible share of laps should be removed, and pit loss should land around 18-26 s per circuit. If not, adjust the thresholds in `config.py` before trusting any model numbers.

---

## Repository layout

```
pitwall/
  config.py      every tunable in one frozen dataclass; output paths
  tables.py      CSV read/write that preserves the dtypes that matter
  ingest.py      FastF1 -> tidy laps, weather alignment, per-lap telemetry aggregates, caching
  clean.py       named filter rules with a drop-count report; fuel correction
  features.py    lags, tyre state, track-normalised telemetry, targets
  splits.py      seeded split by race (or circuit), saved as JSON
  pit_loss.py    track-specific pit-lane loss estimated from green-flag stops
  models.py      persistence, Ridge, XGBoost, per-horizon wrapper, model selection
  layers.py      Dense and causal/valid Conv1D NumPy layers
  activations.py ReLU, tanh, sigmoid, linear + backward passes
  losses.py      masked MSE, MAE, Huber losses + gradients
  optimizers.py  SGD with momentum, Adam, optional L2 weight decay
  neural.py      NumpyMLP and causal TemporalCNN sequence forecaster
  evaluate.py    metrics, breakdowns, error-analysis figure
  strategy.py    pit simulator, recommendation, three-panel chart
  pipeline.py    build_dataset / train_models / recommend_pit
  synthetic.py   FastF1-schema race generator with known ground truth
  demo.py        offline end-to-end demo
  cli.py         command-line entry point
tests/
  test_pitwall.py
  test_neural.py
pitwall_colab.ipynb
requirements.txt
```

### Generated files (under `artifacts/`)

| File | Contents |
|---|---|
| `raw_laps.csv.gz` | tidy laps straight from ingestion |
| `dataset.csv.gz` | cleaned laps + features + targets `y_1..y_5` |
| `splits.json` | race ids per split; **shared with Part 2** |
| `filter_report.csv` | laps dropped by each cleaning rule |
| `pit_loss.csv` | measured pit loss and stop count per circuit |
| `model.joblib` | the best classical model, its feature list and the wear priors |
| `reports/metrics.csv` | per-horizon and cumulative test errors |
| `reports/error_by_*.csv` | errors by horizon, compound, tyre age and race |
| `reports/error_analysis.png` | four-panel error analysis |
| `reports/pit_<race>_<driver>_lap<n>.png` | pit-window recommendation chart |

---

## Part 1 - data, baselines, decision layer

### Ingestion
`ingest.py` loads each race with FastF1 and returns one row per lap with timing converted to seconds, boolean pit/deleted/accuracy flags, and weather attached by taking the **latest sample at or before the end of the lap**. That is a backward-looking join, so nothing from the future leaks in, and a live system could have used the same value. Each race is cached on disk, and a failed round is logged and skipped rather than stopping the run.

Optional car telemetry (`--telemetry`) adds three per-lap driving-style features: share of the lap at full throttle, on the brake, and coasting.

### Cleaning
Each rule is named, and the number of laps it removes is reported.

| Rule | Why |
|---|---|
| missing lap time, stint or tyre age | unusable |
| deleted by race control | invalid time |
| in-lap or out-lap | pit-lane time, not pace |
| lap 1 | standing start |
| track status not green | yellow, safety car, VSC and red-flag laps are not representative |
| non-dry compound | wet running has a different wear regime |
| rain | as above |
| timing flagged inaccurate | FastF1 timing check |
| slower than 107 % of race median | crashes, spins, heavy traffic |
| local outlier | robust z-score (MAD) against the rolling median of the lap's own stint |

### Features

| Group | Features |
|---|---|
| Tyre state | `TyreLife`, `stint_lap`, `FreshTyre`, compound (one-hot), `deg_so_far` (current smoothed pace minus the stint's best lap) |
| Pace history | `lag_delta_0..2`: pace of the last 3 laps relative to `pace_ref` |
| Race state | `fuel_kg`, `Position` |
| Track conditions | `TrackTemp`, `AirTemp`, `Humidity`, `WindSpeed` |
| Telemetry (optional) | speed-trap readings, throttle / brake / coast shares, all taken relative to the race median because absolute levels are track-specific |

### Models
All models share one interface: `fit(X, Y[n, 5])` and `predict(X) -> [n, 5]`. Targets can be missing when a stint ends before the horizon; each horizon is trained on the rows where its target exists.

| Model | Notes |
|---|---|
| Persistence | repeats the last lap's pace; the naive reference |
| Ridge | median imputation, standardisation, alpha chosen from {0.1, 1, 10, 100} on validation |
| XGBoost | one regressor per horizon, depth {3, 5} x trees {200, 400}, learning rate 0.05, chosen on validation |

In the full pipeline (`train_models`), all Part 1 and Part 2 models are compared by cumulative 5-lap error on the test races and the winner is saved for the decision layer.

### Error analysis
`reports/error_analysis.png` shows error versus forecast distance, error by tyre age, predicted versus actual at lap +5, and feature importance. Per-compound, per-tyre-age and per-race tables are written to CSV for deeper digging.

### Decision layer
See [The pit decision](#the-pit-decision). To use it directly:

```python
from pitwall.strategy import PitScenario, recommend, plot_recommendation
import numpy as np

s = PitScenario(lap=20, total_laps=60, forecast=np.array([85.0, 86.0, 87.0, 88.0, 89.0]),
                fresh_pace=83.0, fresh_deg=0.05, pit_loss=22.0)
rec = recommend(s)
print(rec.summary(s))
```

---

## Part 2 - NumPy network and sequence model

The NumPy neural-network primitives, masked multi-output `NumpyMLP`, and causal `TemporalCNN` sequence model are implemented in `layers.py`, `activations.py`, `losses.py`, `optimizers.py`, and `neural.py`. Both neural models ignore missing `NaN` end-of-stint targets, train on the training races with validation early stopping, select model capacity on the validation races, and are evaluated alongside the Part 1 baselines for the saved recommendation model.

**NumPy neural-network library** (`layers.py`, `activations.py`, `losses.py`, `optimizers.py`)
* `Dense` and `Conv1D` (valid and causal padding) layers with forward and backward passes; activations (`relu`, `tanh`, `sigmoid`, `linear`); masked `MSE`, `MAE`, and `Huber` losses with analytical gradients; `SGD` with momentum and `Adam` with optional L2 weight decay.
* Finite-difference gradient-check tests in `tests/test_neural.py` verify analytical gradients for `Dense`, `Conv1D`, all activations, all masked losses, and end-to-end `NumpyMLP` / `TemporalCNN` networks.

**Training the MLP** (`neural.py`)
* Input: the same feature matrix as the baselines, standardised using training-set statistics only. Output: 5 values.
* Supports validation early stopping (`patience`), inverse-time learning-rate decay, L2 weight decay, configurable activation/loss/optimizer, and validation-based hidden-width selection (`32, 64, 128`).

**Deep-learning extension** (`neural.py`)
* `TemporalCNN` applies two causal `Conv1D` layers over the last *L* laps (default 5) of per-lap stint features (left-padded at stint start with an explicit validity channel so stints never leak across boundaries) to predict the same 5 targets, with channel width (`24, 48`) chosen on validation races.
* Integrated with `pipeline.py` and `strategy.py` (`scenario_from_row` calls `predict_at` for causal stint history) and compared against `NumpyMLP`, persistence, Ridge, and XGBoost on per-horizon and cumulative 5-lap MAE.

### Contract between the two halves
* Same data: `dataset.csv.gz`; inputs from `feature_columns()` in `features.py`; targets `y_1..y_5` (NaN means "not observed", so mask them in the loss).
* Same races: `splits.json`. Never re-split.
* Same scoring: `masked_mae`, `horizon_metrics` and `cumulative_mae` from `models.py` / `evaluate.py`.
* Same decision layer: any model that returns `pace_ref + y_hat` for 5 laps can be passed to `scenario_from_row` and compared on the pit recommendation it produces.

---

## Evaluation protocol

* Split by whole race (optionally by circuit, to test on unseen tracks); 70 / 15 / 15 by default, seed 42.
* Hyper-parameters are chosen on validation races only; the test races are scored once.
* Metrics, in seconds: MAE and RMSE per lap ahead (1-5), and **cumulative 5-lap MAE**, the error of the summed time loss, which is what the pit decision actually consumes.
* Error breakdowns by compound, tyre age and race.

Results table, to be completed on real data (generated in `reports/metrics.csv` when `train` runs):

| Model | MAE +1 | MAE +2 | MAE +3 | MAE +4 | MAE +5 | Cum. 5-lap MAE |
|---|---|---|---|---|---|---|
| Persistence | - | - | - | - | - | - |
| Ridge | - | - | - | - | - | - |
| XGBoost | - | - | - | - | - | - |
| NumPy MLP | - | - | - | - | - | - |
| Temporal 1D-CNN | - | - | - | - | - | - |

---

## Verification status

* **Tested:** Part 1 (`tests/test_pitwall.py`, 26 tests) covers cleaning rules, fuel correction, weather alignment, telemetry aggregation, target construction, splits, pit-loss estimation, per-horizon training, and the simulator's logic; Part 2 (`tests/test_neural.py`, 13 tests) covers finite-difference gradient checks for `Dense`, `Conv1D`, activations, masked losses, and end-to-end networks, plus optimizer convergence, weight decay, training-only scaling, validation early stopping, causal stint sequence construction, and synthetic evaluation against persistence and the pit simulator.
* **Synthetic data only so far.** The generator has known ground truth and was used for all numbers produced so far. Those numbers show that the pipeline works, **not** how well it forecasts real races.
* **Not yet run against live FastF1.** `ingest.py` follows the FastF1 3.x API but has not been executed against the real service. Run `ingest` first and inspect the two sanity tables described above.
* XGBoost-specific tests are skipped automatically when XGBoost is not installed.

---

## Assumptions and limitations

* **Fuel model:** linear burn from 110 kg at 0.03 s/kg. Real fuel loads, burn rates and the per-kg effect vary by team and circuit; both constants are in `config.py`.
* **Wear:** the simulator extrapolates beyond the forecast in a straight line and assumes new tyres wear linearly. Real tyres can fall off a cliff.
* **Fresh-tyre pace:** estimated from the start of the current stint, and it assumes the same compound unless adjusted. Track evolution is ignored.
* **Simplifications:** one stop is considered; no traffic after rejoining; no tyre-life limit; no safety-car probability; no tyre-allocation rules. `must_stop` is assumed while the car is in its first stint.
* **Dry running only.** Wet and intermediate laps are discarded.
* **Single-car view.** Gaps, undercut and overcut effects, and competitor strategy are not modelled.
* **Pit loss** is a per-circuit median pooled across the seasons loaded; circuits with fewer than 3 usable stops fall back to 22 s.

The output is an advisory estimate for a modelling project, not a substitute for a real strategy team.

---

## Data source and credits

* Timing, tyre and weather data come from [FastF1](https://docs.fastf1.dev), which reads Formula 1's live-timing feed. Please follow its documentation and terms, and cache data rather than re-downloading it.
* This is an independent academic project. It is not affiliated with or endorsed by Formula 1, the FIA or any team; "F1" and "Formula 1" are trademarks of their respective owners.
