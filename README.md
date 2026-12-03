# PitWindow (`BoxBox` / `pitwall`)

**5-lap Formula 1 tyre-pace forecasting and pit-lap strategy engine — from raw telemetry to live pit-wall recommendations.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Metwaly-beh/BoxBox/blob/main/Bar2-Banzeen.ipynb)

Given a driver's current lap, tyre state, recent pace history, telemetry, and track conditions, **PitWindow** forecasts the next **5 laps of fuel-corrected race pace**, evaluates six model families (from Persistence and Ridge/XGBoost to a from-scratch **NumPy neural network engine** and PyTorch **Causal 1D-CNN & GRU** sequence models), and feeds the forecast into a track-specific pit-loss simulator to output an actionable **optimal pit lap, pit window, and payback lap**.

> Looking for a plain-English walkthrough of every file, equation, and command? Read [GUIDE_CHEATSHEET.md](GUIDE_CHEATSHEET.md) or watch the 1080p vector architecture explainer video ([media/pitwall_explainer.mp4](media/pitwall_explainer.mp4) / interactive [media/pitwall_explainer.html](media/pitwall_explainer.html)).

---

## Contents
1. [How it works](#how-it-works)
2. [Project status](#project-status)
3. [Quick start (Google Colab, Local & Live Data)](#quick-start)
4. [Repository layout](#repository-layout)
5. [Part 1 — Data Engineering, Classical Baselines & Decision Layer](#part-1--data-engineering-classical-baselines--decision-layer)
6. [Part 2 — From-Scratch NumPy Neural Network Engine & DL Sequence Extension](#part-2--from-scratch-numpy-neural-network-engine--dl-sequence-extension)
7. [Benchmark Results (Real 2026 F1 & Synthetic Ground Truth)](#benchmark-results)
8. [Verification & Test Suite](#verification--test-suite)
9. [Assumptions and limitations](#assumptions-and-limitations)
10. [Data sources and credits](#data-sources-and-credits)

---

## How it works

```
Real F1 Races (OpenF1 REST API / FastF1)  ──or──  Synthetic Ground-Truth Races
        │
        ▼
  ingest.py / live.py  tidy laps, backward-causal weather, race-control flags,
                       O(log N) prefix-sum telemetry aggregates, per-race caching
        │
        ▼
  clean.py             10 auditable cleaning rules + linear fuel removal  -> pace_fc
        │
        ▼
  features.py          lag deltas, pace_slope, deg_so_far, strictly causal
                       track-relative telemetry -> 5 same-stint targets: y_1..y_5
        │
        ▼
  splits.py            whole races -> train / val / test (splits.json shared contract)
        │
        ├──> models.py       Persistence, Ridge, XGBoost                  (Part 1)
        ├──> pitwall/nn/     From-scratch NumPy MLP (AdamW, LayerNorm,    (Part 2a)
        │                    Huber/MSE/MAE, LR schedulers, early stopping)
        └──> sequence.py     Causal Dilated 1D-CNN & Multi-layer GRU      (Part 2b)
        │
        ▼
  evaluate.py          champion chosen strictly on VAL; scored ONCE on TEST
                       (MAE +1..+5, Cum. 5-lap MAE + 95% Bootstrap CI, Slope MAE)
        │
        ▼
  strategy.py          5-lap forecast -> cumulative worn-tyre loss vs. circuit pit loss
                       -> optimal pit lap, 1s pit window, payback lap, 3-panel chart,
                          multi-model comparison, and lap-by-lap live stint replay
```

### The prediction problem
For a driver who has just completed lap $t$ in a stint:
* **Fuel-corrected pace (`pace_fc`):** `lap_time_s - 0.03 * fuel_kg`, assuming linear fuel burn from 110 kg across `race_laps`. Removing the ~0.05–0.07 s/lap fuel improvement exposes true tyre wear.
* **Current smoothed pace (`pace_ref`):** mean of the last 3 fuel-corrected laps in the same stint.
* **Targets (`y_1..y_5`):** `y_h = pace_fc(t + h) - pace_ref(t)` for $h = 1 \dots 5$, strictly within the **same stint** (truncated end-of-stint horizons are `NaN` and masked in every model's loss so pit stops never leak into targets).

Predicting pace *deltas* removes circuit/car baselines (74 s Monaco vs. 106 s Spa) so models learn tyre degradation rather than circuit identity. A forecast in seconds is simply `pace_ref + y_hat`.

### The pit decision
The simulator evaluates total remaining race time for pitting at the end of every remaining lap $k \in \{1 \dots n-1\}$:

```
T(k) = sum(worn[1..k])  +  pit_loss  +  sum(fresh[1..n-k])
```

* `worn`: the model's 5-lap forecast, extended linearly beyond lap $+5$ at its fitted non-negative slope.
* `fresh`: fresh-tyre starting pace from the opening laps of the stint plus a per-compound degradation prior learned strictly on training races.
* `pit_loss`: track-specific green-flag pit-lane loss measured directly from the data `(in_lap + out_lap) - 2 * nearby_median` (typically 19–28 s across F1 circuits, 22 s fallback).

Outputs include the **action** (`BOX` if optimal lap falls inside the 5-lap forecast window, else `STAY_OUT`), **optimal pit lap**, **pit window** (all laps within 1.0 s of optimum), **payback lap**, and a 3-panel visual dashboard.

---

## Project status

| Area | Owner | Status |
|---|---|---|
| FastF1 & OpenF1 ingestion, caching, race-control & backward weather alignment | Person 1 | **Complete & Verified (Live 2026 F1)** |
| Auditable 10-rule cleaning, fuel correction, causal feature engineering, race splits | Person 1 | **Complete & Verified** |
| Persistence, Ridge & XGBoost baselines + error analysis + pit-wall simulator | Person 1 | **Complete & Verified** |
| Modular from-scratch NumPy NN library (`layers`, `activations`, `losses`, `optimizers`, `trainer`) | Person 2 | **Complete & Gradient-Checked** |
| NumPy MLP training & tuning (AdamW weight decay, Cosine/Plateau LR, early stopping) | Person 2 | **Complete & Verified** |
| Deep Learning sequence extension (Causal 1D-CNN & Multi-Layer GRU) + full 6-model benchmark | Person 2 | **Complete & Verified** |
| Clean Colab-ready notebook (`Bar2-Banzeen.ipynb`) + live GP replay + cheatsheet guide | Shared | **Complete & Verified** |

---

## Quick start

### Option 1 — Google Colab (recommended for light PCs & GPU acceleration)
1. Click the **Open in Colab** badge above (or upload `Bar2-Banzeen.ipynb`).
2. *(Optional)* Enable GPU via **Runtime → Change runtime type → T4 GPU**.
3. Run **Runtime → Run all**.
   * Cell 0 automatically clones the repository if `pitwall/` is not present, installs only missing dependencies without overwriting Colab's GPU PyTorch, and optionally mounts Google Drive for persistent caching (keeping FastF1's SQLite cache on local `/content/fastf1_cache` to prevent Drive FUSE locks).
   * `USE_REAL_DATA = True` fetches live/recent real F1 Grands Prix (auto-selecting zero-auth OpenF1 with FastF1 support, capped at `MAX_RACES = 10` for fast runs) and automatically runs a live lap-by-lap pit-wall replay on the latest Grand Prix.
   * Set `USE_REAL_DATA = False` for an instant offline smoke test on synthetic races.

### Option 2 — Local CLI
```bash
# 1. Create and populate an isolated virtual environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows (macOS/Linux: .venv/bin/pip)

# 2. Offline end-to-end demo (all 6 models on synthetic races, zero network)
.venv\Scripts\python -m pitwall demo

# 3. Real Formula 1 data pipeline (downloads & caches latest 12 races)
.venv\Scripts\python -m pitwall ingest --years 2026 --max-races 12
.venv\Scripts\python -m pitwall build
.venv\Scripts\python -m pitwall train
.venv\Scripts\python -m pitwall recommend --race 2026_11334 --driver HUL --lap 14

# 4. Live / Latest Grand Prix pit-wall replay (pulls latest GP from OpenF1/FastF1)
.venv\Scripts\python -m pitwall live --driver VER

# 5. Full unit & numerical gradient-checking test suite (48 tests, offline)
.venv\Scripts\python -m unittest discover -s tests -v
```
Use `--root PATH` before the subcommand to change the output directory (default `artifacts/`).
Use `--source fastf1` (with `F1_USERNAME`/`F1_PASSWORD` env vars for 2025+ FastF1 sessions) or `--source openf1` (zero credentials) on `ingest`.

---

## Repository layout

```
pitwall/
  __init__.py          public API exports
  config.py            single source of truth (`Config` dataclass, paths, constants)
  tables.py            dtype-preserving CSV I/O + shared boolean parser
  ingest.py            FastF1 ingestion, caching, backward weather join, prefix-sum telemetry
  live.py              OpenF1 REST API multi-race & latest-GP feed + race-control flag mapping
  clean.py             10 named cleaning filters, fuel correction, vectorized rolling-MAD outliers
  features.py          same-stint targets, lags, pace_slope, causal race-median telemetry, TabularPreprocessor
  splits.py            seeded or chronological whole-race / whole-circuit split (`splits.json`)
  pit_loss.py          green-flag circuit pit-lane loss estimation & fallback lookup
  models.py            Persistence, PerHorizon Ridge & XGBoost baselines, feature importance
  evaluate.py          horizon MAE/RMSE, cumulative 5-lap MAE, 95% bootstrap CIs, slope MAE, plots
  strategy.py          pit simulator, 3-panel visual, multi-model comparison, lap-by-lap stint replay
  sequence.py          Person 2b: causal stint window builder + PyTorch 1D-CNN & GRU models
  pipeline.py          modular stage functions & validation-only champion selection
  synthetic.py         FastF1-schema race generator with known nonlinear wear & pit loss
  demo.py              offline end-to-end demo
  cli.py               CLI entry point (`python -m pitwall ...`)
  nn/                  Person 2a: Modular From-Scratch NumPy Neural Network Library
    __init__.py
    layers.py          Parameter, Layer, Dense (He/Xavier), vectorized causal/valid Conv1D, LayerNorm, Dropout, LastTimestep, Sequential
    activations.py     Sigmoid, Tanh, ReLU, LeakyReLU, SiLU, Linear
    losses.py          NaN-masked MSELoss, MAELoss, HuberLoss
    optimizers.py      SGD (momentum), Adam / AdamW (decoupled weight decay), StepLR, CosineAnnealingLR, ReduceLROnPlateau, clip_grad_norm
    trainer.py         NumPyMLPRegressor & zero-PyTorch fallback NumPyTemporalCNNRegressor with early stopping
tests/
  test_pitwall.py      37 tests covering Part 1 pipeline, causality, OpenF1 adapter, strategy & E2E demo
  test_nn.py           14 tests covering finite-difference gradient checking (< 1e-6) for Dense/Conv1D/LayerNorm/activations/losses, optimizers, NumPy MLP & CNN, and PyTorch 1D-CNN/GRU
Bar2-Banzeen.ipynb     clean, Colab-ready, story-driven end-to-end notebook
media/
  pitwall_explainer.mp4   60s 1080p vector motion graphics architecture explainer (with voiceover)
  pitwall_explainer.html  interactive browser-playable SVG motion graphics source
GUIDE_CHEATSHEET.md    plain-English code guide, math cheatsheet & runbook
requirements.txt       portable dependencies for local & Colab
```

### Generated artifacts (under `artifacts/`)
| File | Contents |
|---|---|
| `raw_laps.csv.gz` | tidy laps straight from OpenF1 / FastF1 / synthetic generator |
| `dataset.csv.gz` | cleaned laps + strictly causal features + targets `y_1..y_5` |
| `splits.json` | disjoint race IDs per split (**shared contract** across all 6 models) |
| `filter_report.csv` | exact lap drop counts for all 10 cleaning rules |
| `pit_loss.csv` | measured green-flag pit-lane loss and stop count per circuit |
| `model.joblib` | validation-selected champion + all trained models, feature metadata & wear priors |
| `reports/metrics.csv` | per-horizon MAE, validation & test cum-5 MAE, 95% bootstrap CIs, slope MAE, latency & params |
| `reports/error_by_*.csv` | slice breakdowns by horizon, compound, tyre age, and race |
| `reports/model_comparison.png` | 4-panel head-to-head comparison (95% CI bars, horizons, compounds, worn-tyre curves) |
| `reports/training_curves.png` | train/val convergence and LR schedules for NumPy MLP, 1D-CNN & GRU |
| `reports/error_analysis.png` | 4-panel diagnostic chart for the champion model |
| `reports/pit_*.png` / `live_*.png` | 3-panel pit-window recommendation & live lap-by-lap stint replay charts |

---

## Part 1 — Data Engineering, Classical Baselines & Decision Layer

### Key Engineering & Clean-Code Improvements
* **Strictly causal weather & telemetry:** Weather attaches via backward `merge_asof` (`weather_t <= lap_end_s`) preserving original row indices cleanly; track-normalized telemetry (`SpeedI1..ST_rel`, throttle/brake/coast) uses an **expanding per-race median over laps $\le L$** so zero future laps leak backwards and live inference matches offline training.
* **Vectorized cleaning & O(log N) telemetry:** Rolling-MAD outlier filtering uses Cython-backed `groupby().rolling().median()` (replacing Python lambdas), and per-lap throttle/brake/coast aggregation uses cumulative prefix sums.
* **Zero test-set leakage:** Both hyperparameter grids and cross-family champion selection use **validation races only**; test races are evaluated strictly once.
* **Shared preprocessing contract (`TabularPreprocessor`):** Median imputation, standard scaling, and one-hot encoding are fit strictly on `train` and shared across Person 1 and Person 2.

---

## Part 2 — From-Scratch NumPy Neural Network Engine & DL Sequence Extension

### 2a. Modular NumPy Neural Network Library (`pitwall/nn/`)
Built from scratch using only `numpy`, generalizing the neuron / feedforward / chain-rule backpropagation foundations of [Victor Zhou's Neural Networks From Scratch](https://victorzhou.com/blog/intro-to-neural-networks/) to vectorized mini-batches:
* **Layers (`layers.py`):** `Dense` (He/Xavier init), vectorized `im2col`/`sliding_window_view` `Conv1D` (valid, symmetric, and causal padding), `LayerNorm` (works on 2D tabular and 3D sequence tensors even at batch size 1), `Dropout` (inverted), `LastTimestep`, and `Sequential` with `state_dict()` checkpointing.
* **Activations (`activations.py`):** Overflow-safe `Sigmoid`, `Tanh`, `ReLU`, `LeakyReLU`, `SiLU`, and `Linear`.
* **NaN-Masked Losses (`losses.py`):** `MSELoss`, `MAELoss`, and `HuberLoss` automatically mask `NaN` end-of-stint targets so unobserved horizons contribute zero loss and zero gradient (warning-free even on all-NaN batches).
* **Optimizers & Schedulers (`optimizers.py`):** `SGD` with momentum, `Adam`/`AdamW` (decoupled weight decay applied only to weight matrices, never biases or norm params), global L2 `clip_grad_norm`, `StepLR`, `CosineAnnealingLR`, and `ReduceLROnPlateau`.
* **Numerical Gradient Checking (`tests/test_nn.py`):** Central finite differences ($\epsilon = 10^{-6}$) verify `Dense`, `Conv1D` (valid/symmetric/causal), `LayerNorm` (2D & 3D), every activation, every NaN-masked loss, and full multi-layer `Sequential` MLP & Conv1D networks to **$< 10^{-6}$ relative error**.
* **Trainers (`trainer.py`):** `NumPyMLPRegressor` tunes hidden width (`64x32`, `128x64`), activation (`SiLU`, `ReLU`), weight decay, and LR schedule (`cosine`, `plateau`) with validation early stopping; `NumPyTemporalCNNRegressor` provides a pure-NumPy causal 1D-CNN fallback when PyTorch is absent.

### 2b. Deep Learning Sequence Extension (`pitwall/sequence.py`)
`build_stint_sequences()` builds strictly causal `(N, seq_len=8, F+1)` rolling stint windows (aligned 1-to-1 with `dataset.csv.gz`, never crossing a stint boundary, left-padded with an explicit validity-mask channel) for two PyTorch architectures (GPU-accelerated on Colab, CPU-ready locally):
* **Causal Dilated Temporal 1D-CNN (`seq_cnn`):** Residual left-padded dilated 1D convolutions (`dilation = 1, 2`) + LayerNorm + GELU + current-lap residual skip connection.
* **Multi-Layer GRU (`seq_gru`):** 2-layer GRU over the 8-lap stint history + LayerNorm + current-lap residual skip connection.

---

## Benchmark Results

### 1. Real 2026 Formula 1 Season (12 Grands Prix, 14,252 raw → 9,033 clean laps, OpenF1)
Held-out race-level test benchmark across 12 real 2026 dry Grands Prix (Spa-Francorchamps, Hungaroring, Zandvoort, Madring, Baku, Kuala Lumpur, Singapore, Austin, Mexico City, Interlagos, Las Vegas, Lusail):

| Model | MAE +1 (s) | MAE +2 (s) | MAE +3 (s) | MAE +4 (s) | MAE +5 (s) | Val Cum-5 (s) | Test Cum-5 (s) | 95% Bootstrap CI | Slope MAE (s/lap) | Train (s) | Infer (ms/1k) | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Persistence** | 0.231 | 0.281 | 0.332 | 0.376 | 0.430 | 1.633 | 1.430 | `[1.346, 1.515]` | 0.085 | 0.0 | 0.4 | 0 |
| **Ridge** | 0.217 | 0.260 | 0.299 | 0.343 | 0.386 | 1.508 | 1.210 | `[1.133, 1.280]` | 0.081 | 0.3 | 9.3 | 115 |
| **XGBoost** | **0.207** | **0.238** | **0.272** | **0.285** | **0.301** | 1.414 | **0.949** | `[0.886, 1.012]` | 0.064 | 3.8 | 13.2 | 13,944 |
| **NumPy MLP** *(scratch)* | 0.218 | 0.254 | 0.288 | 0.301 | 0.333 | 1.404 | 1.071 | `[0.997, 1.142]` | 0.064 | **2.4** | **5.8** | 3,909 |
| **Temporal 1D-CNN** | 0.228 | 0.256 | 0.282 | 0.313 | 0.362 | 1.507 | 1.162 | `[1.091, 1.231]` | 0.066 | 14.5 | 29.8 | 33,173 |
| **GRU** *(val champion)* | 0.214 | 0.248 | 0.284 | 0.310 | 0.319 | **1.398** | 1.030 | `[0.960, 1.099]` | **0.062** | 8.0 | 28.6 | 33,269 |

**Measured Real 2026 F1 Circuit Pit-Lane Losses (green-flag stops):**
Zandvoort `19.56 s` (36 stops) · Spa `20.75 s` (9) · Austin `21.31 s` (30) · Hungaroring `22.16 s` (40) · Mexico City `23.74 s` (20) · Singapore `23.93 s` (20) · Madring `26.68 s` (13) · Interlagos `26.88 s` (47) · Lusail `27.82 s` (27).

### 2. Synthetic Ground-Truth Season (14 Races, Known Quadratic Wear + Noise)
| Model | MAE +1 (s) | MAE +2 (s) | MAE +3 (s) | MAE +4 (s) | MAE +5 (s) | Test Cum-5 (s) | 95% Bootstrap CI | Slope MAE (s/lap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Persistence** | 0.223 | 0.253 | 0.295 | 0.355 | 0.401 | 1.322 | `[1.265, 1.373]` | 0.086 |
| **Ridge** | 0.178 | 0.184 | 0.184 | 0.192 | 0.188 | 0.624 | `[0.600, 0.650]` | 0.051 |
| **XGBoost** | 0.175 | 0.178 | 0.179 | 0.185 | 0.182 | 0.575 | `[0.551, 0.599]` | 0.051 |
| **NumPy MLP** *(scratch)* | 0.177 | 0.184 | 0.183 | 0.190 | 0.185 | 0.604 | `[0.577, 0.630]` | 0.051 |
| **Temporal 1D-CNN** | **0.175** | **0.176** | **0.176** | **0.183** | **0.181** | **0.557** | `[0.534, 0.580]` | **0.051** |
| **GRU** | 0.177 | 0.179 | 0.180 | 0.184 | 0.184 | 0.577 | `[0.552, 0.601]` | 0.052 |

**Key Takeaways:**
* On **real 2026 F1 races**, every learned model beats Persistence by 15–34%. **XGBoost** leads cumulative test error (`0.949 s`), **GRU** wins validation selection (`1.398 s`) and achieves the sharpest degradation slope accuracy (`0.062 s/lap`), and our **from-scratch NumPy MLP** (`1.071 s`) outperforms Ridge (`1.210 s`) while offering the fastest learned inference (`5.8 ms / 1k laps`) and smallest neural footprint (`3,909` params).
* On **clean nonlinear ground-truth data**, **Temporal 1D-CNN** achieves the best cumulative 5-lap accuracy (`0.557 s`), confirming that multi-lap stint convolutions extract higher-order curvature when signal-to-noise is high.

---

## Verification & Test Suite

* **51 automated tests passing (`python -m unittest discover -s tests -v`):**
  * `tests/test_pitwall.py` (37 tests): ingestion, backward weather alignment, telemetry prefix-sums, OpenF1 + race-control adapter, cleaning & fuel correction, strict telemetry causality, chronological/race/circuit splits, pit-loss estimation, classical baselines, bootstrap CIs, pit strategy closed-form vs. brute-force & monotonicity, and full Part 1 + Part 2 end-to-end demo.
  * `tests/test_nn.py` (14 tests): central finite-difference numerical gradient checks (`< 1e-6` relative error) for `Dense`, `Conv1D` (valid/symmetric/causal), `LayerNorm` (2D & 3D), `Sigmoid`, `Tanh`, `ReLU`, `LeakyReLU`, `SiLU`, `Linear`, NaN-masked `MSELoss`/`MAELoss`/`HuberLoss` (plus all-NaN zero-warning & NaN-perturbation invariance), deep `Sequential` MLP & Conv1D networks, AdamW decoupled decay, LR schedulers, `NumPyMLPRegressor` & `NumPyTemporalCNNRegressor` strategy integration, causal stint sequence isolation, and PyTorch `1D-CNN` + `GRU`.
* **Notebook verified end-to-end:** All 26 cells of `Bar2-Banzeen.ipynb` executed sequentially without error.
* **Live F1 verified:** Tested against 12 real 2026 Grands Prix and live lap-by-lap replay of the 2026 Qatar GP (Lusail).

---

## Assumptions and limitations

* **Fuel model:** Linear burn from 110 kg at 0.03 s/kg (configurable in `pitwall/config.py`). Real fuel loads and burn rates vary slightly by team, lift-and-coast, and circuit.
* **Post-horizon extrapolation:** Beyond the 5-lap model horizon, stay-out pace is extrapolated linearly at a non-negative slope; abrupt thermal "tyre cliffs" beyond lap $+5$ are not explicitly modelled.
* **Single-car clean-air strategy:** Models one pit stop in clean air without traffic rejoin penalties, undercut/overcut gaps to rivals, safety-car probability, or compound-allocation rules.
* **Dry running only:** Wet and intermediate laps are excluded because wet wear follows a fundamentally different regime.

The system is an academic race-engineering and machine-learning project, not a substitute for an F1 strategy desk.

---

## Data sources and credits

* **Live & Historical F1 Data:** [OpenF1 API](https://openf1.org) (zero-auth REST API powering default multi-race ingestion and live GP replay) and [FastF1](https://docs.fastf1.dev) (optional full car telemetry & F1 live-timing archive).
* **NumPy Neural Network Reference:** Structured around the backpropagation and gradient-descent principles from [Victor Zhou — *Machine Learning for Beginners: An Introduction to Neural Networks*](https://victorzhou.com/blog/intro-to-neural-networks/).
* Independent academic project; not affiliated with or endorsed by Formula 1, the FIA, or any F1 team.
