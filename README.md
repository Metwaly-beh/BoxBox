# Pit-Wall: 5-lap pace forecast + pit-lap recommendation (Person 1)

Data pipeline, classical baselines and decision layer. Person 2's NumPy MLP and
sequence model plug into the same dataset, split and metrics.

```bash
pip install -r requirements.txt
python -m pitwall demo                      # whole pipeline on synthetic races, no network
python -m pitwall ingest --years 2023 2024  # real data via FastF1 (add --telemetry for car data)
python -m pitwall build                     # clean -> fuel-correct -> features -> race split
python -m pitwall train                     # Ridge + XGBoost vs persistence, error analysis
python -m pitwall recommend --race 2024_05 --driver VER --lap 28
python -m unittest discover -s tests
```

## Layout
| module | job |
|---|---|
| `ingest.py` | FastF1 -> one row per lap; weather aligned backwards in time; optional per-lap throttle/brake/coast aggregates; per-race CSV cache |
| `clean.py` | named filter rules with a drop-count report; fuel correction; robust outlier removal |
| `features.py` | lags, tyre state, track-normalised telemetry, 5 targets |
| `splits.py` | seeded split by race (or by circuit); saved to `splits.json` |
| `models.py` | persistence, Ridge, XGBoost; one regressor per horizon; hyper-parameters picked on validation |
| `evaluate.py` | MAE/RMSE per lap, cumulative 5-lap MAE, breakdowns by compound / tyre age / race |
| `pit_loss.py` | track-specific pit loss measured from green-flag stops (fallback 22 s) |
| `strategy.py` | pit simulator + recommendation + 3-panel pit-window chart |
| `synthetic.py` | FastF1-schema race generator with known ground truth (demo + tests) |

## Design decisions
* **Fuel correction**: `pace_fc = lap_time - 0.03 s/kg * fuel_kg`, fuel burning linearly from 110 kg. Both constants live in `config.py`.
* **Targets are relative**: `y_h = pace(t+h) - pace_ref(t)`, where `pace_ref` is the mean of the last 3 corrected laps. This removes track/car/driver level so the model learns wear. Forecast seconds = `pace_ref + y_hat`; the error is identical in both spaces.
* **Targets stay inside the stint**, so a pit stop never leaks into them. Stint ends give NaN targets, which are masked per horizon.
* **Split by race** (`by="circuit"` holds out whole tracks). `splits.json` is the shared contract for Person 2.
* **Pit loss** = (in-lap + out-lap) - 2 x normal lap, over green-flag stops, median per circuit.

## Decision layer
Compares total remaining race time for boxing at the end of each lap k: laps on the stay-out curve (model forecast, then its slope continued), plus pit loss, plus laps on a new set (starting pace from the stint's first laps, wear rate from the training data per compound). Outputs the optimum, the pit window (within 1 s of it), and the payback lap (when cumulative time lost on worn tyres exceeds pit loss). If the optimum lies beyond the 5-lap forecast it says STAY OUT and reports the projected lap.

Simplifications: linear wear, no traffic rejoin, no tyre-life cap, one stop. `must_stop` is assumed while the car is in its first stint.

## For Person 2
`dataset.csv.gz` holds features + `y_1..y_5`; `feature_columns()` gives the model inputs; `splits.json` the races; `Persistence`, `masked_mae`, `horizon_metrics`, `cumulative_mae` give comparable scores.

## Verification status
Unit tests and the offline demo pass on synthetic data. `ingest.py` was written against the FastF1 3.x API but has **not** been run against live FastF1 yet; run `ingest` first and check `artifacts/filter_report.csv` and `pit_loss.csv` for plausibility (pit loss should land around 18-26 s).
