"""End-to-end stages: build dataset -> train baselines -> recommend a pit lap."""
from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd

from .clean import clean_laps
from .config import Config
from .evaluate import cumulative_mae, error_analysis, plot_error_analysis
from .features import build_features, feature_columns
from .models import Persistence, candidates, feature_importance, fit_best
from .pit_loss import circuit_pit_loss, estimate_stop_losses, lookup_pit_loss
from .splits import apply_split, load_split, make_split, save_split
from .strategy import fresh_deg_prior, plot_recommendation, recommend, scenario_from_row
from .tables import read_table, write_table

log = logging.getLogger(__name__)


def build_dataset(cfg: Config, raw: pd.DataFrame | None = None, split_by: str = "race_id") -> pd.DataFrame:
    """raw laps -> pit-loss table, cleaned + featurised dataset, race-level split (all saved to cfg.root)."""
    raw = read_table(cfg.raw_path) if raw is None else raw

    write_table(circuit_pit_loss(estimate_stop_losses(raw, cfg)), cfg.pit_loss_path)   # needs in/out laps
    clean, report = clean_laps(raw, cfg)
    data = build_features(clean, cfg)

    write_table(report, cfg.filter_report_path)
    write_table(data, cfg.dataset_path)
    save_split(make_split(data, cfg, by=split_by), cfg.splits_path)
    log.info("dataset: %d laps from %d races (%d raw laps)", len(data), data["race_id"].nunique(), len(raw))
    return data


def train_models(cfg: Config) -> pd.DataFrame:
    """Fit Ridge + XGBoost (hyper-parameters chosen on val), score all models on the held-out test races."""
    data = read_table(cfg.dataset_path)
    parts = apply_split(data, load_split(cfg.splits_path))
    numeric, categorical = feature_columns(data, cfg)
    features = [*numeric, *categorical]
    xy = {k: (v[features], v[cfg.target_cols].to_numpy()) for k, v in parts.items()}

    fitted = {"persistence": Persistence(cfg.horizon)}
    chosen = {}
    for family, grid in candidates(numeric, categorical, cfg.seed).items():
        name, model, scores = fit_best(grid, *xy["train"], *xy["val"])
        log.info("%s: picked %s (val MAE %.4f)", family, name, scores[name])
        fitted[family], chosen[family] = model, name

    X_te, Y_te = xy["test"]
    preds = {name: m.predict(X_te) for name, m in fitted.items()}
    analysis = error_analysis(parts["test"], Y_te, preds)

    summary = analysis["horizon"].pivot(index="model", columns="horizon", values="mae").add_prefix("mae_h")
    summary["cum5_mae"] = pd.Series({n: cumulative_mae(Y_te, P) for n, P in preds.items()})
    summary["chosen"] = pd.Series(chosen)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.reports_dir / "metrics.csv")
    for key, table in analysis.items():
        table.to_csv(cfg.reports_dir / f"error_by_{key}.csv", index=False)

    best = "xgboost" if summary.loc["xgboost", "cum5_mae"] <= summary.loc["ridge", "cum5_mae"] else "ridge"
    plot_error_analysis(analysis, Y_te, preds[best], f"{best} {chosen[best]}",
                        feature_importance(fitted["xgboost"]), cfg.reports_dir / "error_analysis.png")

    joblib.dump({"model": fitted[best], "name": best, "features": features,
                 "deg_prior": fresh_deg_prior(parts["train"])}, cfg.model_path)
    return summary


def recommend_pit(cfg: Config, race_id: str, driver: str, lap: int) -> str:
    """Forecast the next laps for (race, driver, lap), simulate pit options, write the visual."""
    data = read_table(cfg.dataset_path)
    bundle = joblib.load(cfg.model_path)
    hit = data[(data["race_id"] == race_id) & (data["Driver"] == driver) & (data["LapNumber"] == lap)]
    if hit.empty:
        raise SystemExit(f"no clean lap for {driver} on lap {lap} of {race_id} (pit/SC/outlier laps are removed)")

    row = hit.iloc[0]
    pit_loss = lookup_pit_loss(read_table(cfg.pit_loss_path), row["circuit"], cfg)
    scenario = scenario_from_row(data, hit.index[0], bundle["model"], bundle["features"], cfg, pit_loss,
                                 bundle["deg_prior"])
    rec = recommend(scenario, cfg.window_tolerance_s)
    out = cfg.reports_dir / f"pit_{race_id}_{driver}_lap{lap}.png"
    plot_recommendation(scenario, rec, out, f"{row['circuit']} - {driver}, lap {lap}, {row['Compound']} "
                                           f"({int(row['TyreLife'])} laps old), pit loss {pit_loss:.1f}s")
    return f"{rec.summary(scenario)}\nchart: {out}"
