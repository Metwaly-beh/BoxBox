"""End-to-end stages: build dataset -> train all models -> recommend pit lap / live replay."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .clean import clean_laps
from .config import Config
from .evaluate import (
    bootstrap_cumulative_mae_ci,
    cumulative_mae,
    degradation_slope_mae,
    error_analysis,
    plot_error_analysis,
    plot_model_comparison,
    plot_training_curves,
)
from .features import build_features, feature_columns
from .models import Persistence, candidates, count_parameters, feature_importance, fit_best
from .nn import fit_best_numpy_mlp
from .pit_loss import circuit_pit_loss, estimate_stop_losses, lookup_pit_loss
from .sequence import fit_best_sequence_model, torch_available
from .splits import apply_split, load_split, make_split, save_split
from .strategy import (
    compare_pit_recommendations,
    fresh_deg_prior,
    plot_recommendation,
    plot_stint_replay,
    recommend,
    scenario_from_row,
    simulate_stint_decisions,
)
from .tables import read_table, write_table

log = logging.getLogger(__name__)

_REQUIRED_RAW = {
    "race_id", "circuit", "Driver", "LapNumber", "Stint", "Compound", "TyreLife",
    "lap_time_s", "TrackStatus", "pit_in", "pit_out", "race_laps",
}


def predict_model(model, df_part: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Dispatch prediction seamlessly between tabular models and sequence models."""
    if getattr(model, "requires_full_frame", False):
        return np.asarray(model.predict(df_part), dtype=float)
    return np.asarray(model.predict(df_part[features]), dtype=float)


def build_dataset(
    cfg: Config,
    raw: pd.DataFrame | None = None,
    split_by: str = "race_id",
    chronological: bool = False,
) -> pd.DataFrame:
    """Raw laps -> pit-loss table, cleaned + featurised dataset, race-level split."""
    raw = read_table(cfg.raw_path) if raw is None else raw
    if raw is None or raw.empty:
        raise ValueError("no raw laps: run `ingest(...)` (or `make_season(...)`) before building the dataset")
    missing = _REQUIRED_RAW - set(raw.columns)
    if missing:
        raise ValueError(f"raw laps are missing required columns: {sorted(missing)}")

    write_table(circuit_pit_loss(estimate_stop_losses(raw, cfg)), cfg.pit_loss_path)
    clean, report = clean_laps(raw, cfg)
    if clean.empty:
        raise ValueError("cleaning removed every lap; check the filter report and raw data")
    data = build_features(clean, cfg)
    if data.empty:
        raise ValueError("no training rows after feature construction; load more races or lower min_history")

    write_table(report, cfg.filter_report_path)
    write_table(data, cfg.dataset_path)
    save_split(make_split(data, cfg, by=split_by, chronological=chronological), cfg.splits_path)
    log.info("dataset: %d laps from %d races (%d raw laps)", len(data), data["race_id"].nunique(), len(raw))
    return data


def load_splits_and_features(cfg: Config) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """Load the shared dataset + ``splits.json`` contract and return ``(parts, numeric, categorical)``."""
    data = read_table(cfg.dataset_path)
    if data.empty:
        raise ValueError("the dataset is empty; run build_dataset() first")
    parts = apply_split(data, load_split(cfg.splits_path))
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"the {name} split is empty; load more races/seasons before training")
    numeric, categorical = feature_columns(data, cfg)
    return parts, numeric, categorical


def train_classical_baselines(
    parts: dict[str, pd.DataFrame],
    numeric: list[str],
    categorical: list[str],
    cfg: Config,
) -> tuple[dict[str, object], dict[str, str], dict[str, float]]:
    """Person 1: fit Persistence, Ridge, and XGBoost (hyper-parameters tuned on validation)."""
    features = [*numeric, *categorical]
    X_tr, Y_tr = parts["train"][features], parts["train"][cfg.target_cols].to_numpy(dtype=float)
    X_va, Y_va = parts["val"][features], parts["val"][cfg.target_cols].to_numpy(dtype=float)

    fitted: dict[str, object] = {"persistence": Persistence(cfg.horizon)}
    chosen: dict[str, str] = {}
    train_times: dict[str, float] = {"persistence": 0.0}

    for family, grid in candidates(numeric, categorical, cfg.seed).items():
        t0 = time.perf_counter()
        try:
            name, model, scores = fit_best(grid, X_tr, Y_tr, X_va, Y_va)
        except Exception as exc:
            log.warning("%s family skipped: %s", family, exc)
            continue
        train_times[family] = time.perf_counter() - t0
        log.info("%s: picked %s (val MAE %.4f, %.1fs)", family, name, scores[name], train_times[family])
        fitted[family], chosen[family] = model, name
    return fitted, chosen, train_times


def train_numpy_mlp_stage(
    parts: dict[str, pd.DataFrame],
    numeric: list[str],
    categorical: list[str],
    cfg: Config,
    epochs: int = 80,
) -> tuple[dict[str, object], dict[str, str], dict[str, float], dict[str, dict[str, list[float]]]]:
    """Person 2a: tune and train the from-scratch NumPy MLP on the shared splits."""
    features = [*numeric, *categorical]
    X_tr, Y_tr = parts["train"][features], parts["train"][cfg.target_cols].to_numpy(dtype=float)
    X_va, Y_va = parts["val"][features], parts["val"][cfg.target_cols].to_numpy(dtype=float)

    t0 = time.perf_counter()
    name, mlp, scores = fit_best_numpy_mlp(
        numeric, categorical, X_tr, Y_tr, X_va, Y_va,
        horizon=cfg.horizon, seed=cfg.seed, epochs=epochs,
    )
    elapsed = time.perf_counter() - t0
    log.info("numpy_mlp: picked %s (val MAE %.4f, %.1fs)", name, scores[name], elapsed)
    return {"numpy_mlp": mlp}, {"numpy_mlp": name}, {"numpy_mlp": elapsed}, {"numpy_mlp": mlp.history_}


def train_sequence_stage(
    parts: dict[str, pd.DataFrame],
    numeric: list[str],
    categorical: list[str],
    cfg: Config,
    epochs: int = 60,
) -> tuple[dict[str, object], dict[str, str], dict[str, float], dict[str, dict[str, list[float]]]]:
    """Person 2b: tune and train Causal Temporal 1D-CNN and Multi-Layer GRU sequence models."""
    fitted: dict[str, object] = {}
    chosen: dict[str, str] = {}
    train_times: dict[str, float] = {}
    histories: dict[str, dict[str, list[float]]] = {}

    if not torch_available():
        log.warning("PyTorch not installed; falling back to pure-NumPy Causal 1D-CNN")
        from .nn import NumPyCNNConfig, NumPyTemporalCNNRegressor

        Y_tr = parts["train"][cfg.target_cols].to_numpy(dtype=float)
        Y_va = parts["val"][cfg.target_cols].to_numpy(dtype=float)
        t0 = time.perf_counter()
        model = NumPyTemporalCNNRegressor(
            numeric, categorical, horizon=cfg.horizon,
            cnn_cfg=NumPyCNNConfig(channels=32, seq_len=min(cfg.seq_len, 6), epochs=epochs, seed=cfg.seed),
        ).fit(parts["train"], Y_tr, parts["val"], Y_va)
        elapsed = time.perf_counter() - t0
        fitted["seq_cnn"] = model
        chosen["seq_cnn"] = f"numpy_cnn(ch=32,L={model.cfg.seq_len})"
        train_times["seq_cnn"] = elapsed
        histories["seq_cnn"] = model.history_
        return fitted, chosen, train_times, histories

    Y_tr = parts["train"][cfg.target_cols].to_numpy(dtype=float)
    Y_va = parts["val"][cfg.target_cols].to_numpy(dtype=float)

    for arch, key in (("cnn", "seq_cnn"), ("gru", "seq_gru")):
        t0 = time.perf_counter()
        try:
            name, seq_model, scores = fit_best_sequence_model(
                arch, numeric, categorical,
                parts["train"], Y_tr,
                parts["val"], Y_va,
                horizon=cfg.horizon, seq_len=cfg.seq_len, seed=cfg.seed, epochs=epochs,
            )
        except Exception as exc:
            log.warning("%s skipped: %s", key, exc)
            continue
        train_times[key] = time.perf_counter() - t0
        fitted[key], chosen[key] = seq_model, name
        histories[key] = seq_model.history_
        log.info("%s: picked %s (val MAE %.4f, %.1fs)", key, name, scores[name], train_times[key])
    return fitted, chosen, train_times, histories


def evaluate_and_save_suite(
    parts: dict[str, pd.DataFrame],
    numeric: list[str],
    categorical: list[str],
    fitted: dict[str, object],
    chosen: dict[str, str],
    train_times: dict[str, float],
    histories: dict[str, dict[str, list[float]]],
    cfg: Config,
) -> pd.DataFrame:
    """Select champion strictly on validation, score all models ONCE on test, write reports & bundle."""
    features = [*numeric, *categorical]
    Y_va = parts["val"][cfg.target_cols].to_numpy(dtype=float)
    Y_te = parts["test"][cfg.target_cols].to_numpy(dtype=float)

    val_cum5 = {n: cumulative_mae(Y_va, predict_model(m, parts["val"], features)) for n, m in fitted.items()}

    preds: dict[str, np.ndarray] = {}
    infer_ms: dict[str, float] = {}
    n_params: dict[str, int] = {}
    for name, m in fitted.items():
        t0 = time.perf_counter()
        preds[name] = predict_model(m, parts["test"], features)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        infer_ms[name] = elapsed_ms / max(len(parts["test"]), 1) * 1000.0
        n_params[name] = count_parameters(m)

    analysis = error_analysis(parts["test"], Y_te, preds)
    summary = analysis["horizon"].pivot(index="model", columns="horizon", values="mae").add_prefix("mae_h")
    summary = summary.reindex(list(fitted.keys()))

    ci_table = {n: bootstrap_cumulative_mae_ci(Y_te, P, seed=cfg.seed) for n, P in preds.items()}
    summary["val_cum5_mae"] = pd.Series(val_cum5)
    summary["cum5_mae"] = pd.Series({n: ci[0] for n, ci in ci_table.items()})
    summary["cum5_ci_lo"] = pd.Series({n: ci[1] for n, ci in ci_table.items()})
    summary["cum5_ci_hi"] = pd.Series({n: ci[2] for n, ci in ci_table.items()})
    summary["slope_mae"] = pd.Series({n: degradation_slope_mae(Y_te, P) for n, P in preds.items()})
    summary["train_s"] = pd.Series(train_times)
    summary["infer_ms_1k"] = pd.Series(infer_ms)
    summary["n_params"] = pd.Series(n_params)
    summary["chosen"] = pd.Series(chosen)

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.reports_dir / "metrics.csv")
    for key, table in analysis.items():
        table.to_csv(cfg.reports_dir / f"error_by_{key}.csv", index=False)

    # Strict validation-only model selection (zero test leakage).
    learned = [n for n in fitted if n != "persistence"]
    val_scores = summary.loc[learned, "val_cum5_mae"].dropna() if learned else pd.Series(dtype=float)
    best = str(val_scores.idxmin()) if not val_scores.empty else "persistence"
    log.info(
        "champion selected on validation: %s (val cum5 MAE %.3fs | test cum5 MAE %.3fs)",
        best,
        summary.loc[best, "val_cum5_mae"],
        summary.loc[best, "cum5_mae"],
    )

    importance = (
        feature_importance(fitted[best])
        if best in ("ridge", "xgboost")
        else (
            feature_importance(fitted["xgboost"])
            if "xgboost" in fitted
            else (feature_importance(fitted["ridge"]) if "ridge" in fitted else None)
        )
    )
    plot_error_analysis(
        analysis,
        Y_te,
        preds[best],
        f"{best} {chosen.get(best, '')}".strip(),
        importance,
        cfg.reports_dir / "error_analysis.png",
    )
    plot_model_comparison(summary, analysis, parts["test"], Y_te, preds, cfg.reports_dir / "model_comparison.png")
    if histories:
        plot_training_curves(histories, cfg.reports_dir / "training_curves.png")

    joblib.dump(
        {
            "model": fitted[best],
            "all_models": fitted,
            "name": best,
            "chosen": chosen,
            "features": features,
            "numeric": numeric,
            "categorical": categorical,
            "target_cols": cfg.target_cols,
            "horizon": cfg.horizon,
            "seq_len": cfg.seq_len,
            "deg_prior": fresh_deg_prior(parts["train"]),
        },
        cfg.model_path,
    )
    return summary


def train_models(
    cfg: Config,
    include_nn: bool = True,
    include_dl: bool = True,
    nn_epochs: int = 80,
    dl_epochs: int = 60,
) -> pd.DataFrame:
    """Run all training stages (Person 1 baselines + Person 2 NumPy MLP & DL Sequence models)."""
    parts, numeric, categorical = load_splits_and_features(cfg)
    fitted, chosen, train_times = train_classical_baselines(parts, numeric, categorical, cfg)
    histories: dict[str, dict[str, list[float]]] = {}

    if include_nn:
        try:
            f_nn, c_nn, t_nn, h_nn = train_numpy_mlp_stage(parts, numeric, categorical, cfg, epochs=nn_epochs)
            fitted.update(f_nn)
            chosen.update(c_nn)
            train_times.update(t_nn)
            histories.update(h_nn)
        except Exception as exc:
            log.warning("numpy_mlp skipped: %s", exc)

    if include_dl:
        f_dl, c_dl, t_dl, h_dl = train_sequence_stage(parts, numeric, categorical, cfg, epochs=dl_epochs)
        fitted.update(f_dl)
        chosen.update(c_dl)
        train_times.update(t_dl)
        histories.update(h_dl)

    return evaluate_and_save_suite(parts, numeric, categorical, fitted, chosen, train_times, histories, cfg)


def recommend_pit(
    cfg: Config,
    race_id: str,
    driver: str,
    lap: int,
    model_name: str | None = None,
) -> str:
    """Forecast the next 5 laps for ``(race_id, driver, lap)``, simulate pit options, write visual."""
    data = read_table(cfg.dataset_path)
    if data.empty:
        raise ValueError("the dataset is empty; run build_dataset() first")
    if not cfg.model_path.exists():
        raise FileNotFoundError(f"no trained model at {cfg.model_path}; run train_models() first")
    bundle = joblib.load(cfg.model_path)

    if model_name is not None:
        all_models = bundle.get("all_models", {})
        if model_name not in all_models:
            raise ValueError(f"model {model_name!r} not in bundle; available: {sorted(all_models)}")
        model = all_models[model_name]
        active_name = model_name
    else:
        model = bundle["model"]
        active_name = bundle.get("name", "model")

    hit = data[(data["race_id"] == race_id) & (data["Driver"] == driver) & (data["LapNumber"] == lap)]
    if hit.empty:
        available = (
            data.loc[(data["race_id"] == race_id) & (data["Driver"] == driver), "LapNumber"]
            .astype(int)
            .tolist()
        )
        hint = f"available clean laps: {available}" if available else "no clean laps for that driver in that race"
        raise ValueError(
            f"no clean lap for {driver} on lap {lap} of {race_id} "
            f"(pit/SC/outlier laps are removed); {hint}"
        )

    row = hit.iloc[0]
    pit_loss = lookup_pit_loss(read_table(cfg.pit_loss_path), row["circuit"], cfg)
    scenario = scenario_from_row(data, hit.index[0], model, bundle["features"], cfg, pit_loss, bundle["deg_prior"])
    rec = recommend(scenario, cfg.window_tolerance_s)
    out = cfg.reports_dir / f"pit_{race_id}_{driver}_lap{lap}.png"
    plot_recommendation(
        scenario,
        rec,
        out,
        f"{row['circuit']} - {driver}, lap {lap}, {row['Compound']} ({int(row['TyreLife'])} laps old), "
        f"pit loss {pit_loss:.1f}s [{active_name}]",
    )
    return f"{rec.summary(scenario)}\nchart: {out}"


def compare_models_on_pit_call(
    cfg: Config,
    race_id: str,
    driver: str,
    lap: int,
) -> pd.DataFrame:
    """Compare pit-wall recommendations across every trained model at ``(race_id, driver, lap)``."""
    data = read_table(cfg.dataset_path)
    bundle = joblib.load(cfg.model_path)
    hit = data[(data["race_id"] == race_id) & (data["Driver"] == driver) & (data["LapNumber"] == lap)]
    if hit.empty:
        raise ValueError(f"no clean lap for {driver} on lap {lap} of {race_id}")
    idx = int(hit.index[0])
    row = hit.iloc[0]
    pit_loss = lookup_pit_loss(read_table(cfg.pit_loss_path), row["circuit"], cfg)

    stint_slice = data[
        (data["race_id"] == race_id)
        & (data["Driver"] == driver)
        & (data["Stint"] == row["Stint"])
        & (data["LapNumber"] <= row["LapNumber"])
    ].sort_values("LapNumber")

    forecasts: dict[str, np.ndarray] = {}
    for name, m in bundle.get("all_models", {bundle["name"]: bundle["model"]}).items():
        if getattr(m, "requires_full_frame", False):
            forecasts[name] = np.asarray(m.predict(stint_slice)[-1], dtype=float)
        else:
            forecasts[name] = np.asarray(m.predict(data.loc[[idx], bundle["features"]])[0], dtype=float)
    return compare_pit_recommendations(data, idx, forecasts, cfg, pit_loss, bundle["deg_prior"])


def run_live_replay(
    cfg: Config,
    driver: str | None = None,
    prefer_openf1: bool = True,
) -> tuple[pd.DataFrame, str, dict[str, Path]]:
    """Fetch the latest real F1 Grand Prix and run a lap-by-lap live pit-wall strategy replay."""
    from .live import fetch_latest_race

    if not cfg.model_path.exists():
        raise FileNotFoundError(f"no trained model at {cfg.model_path}; run train_models() first")
    bundle = joblib.load(cfg.model_path)
    model = bundle["model"]
    features = bundle["features"]

    raw_live, source = fetch_latest_race(cfg, prefer_openf1=prefer_openf1)
    clean_live, _ = clean_laps(raw_live, cfg)
    feat_live = build_features(clean_live, cfg)
    if feat_live.empty:
        raise RuntimeError(f"latest race from {source} yielded no clean dry laps")

    for col in features:
        if col not in feat_live.columns:
            feat_live[col] = np.nan

    live_pl_table = circuit_pit_loss(estimate_stop_losses(raw_live, cfg))
    circuit = str(feat_live["circuit"].iloc[0])
    if not live_pl_table.empty:
        pit_loss = lookup_pit_loss(live_pl_table, circuit, cfg)
    elif cfg.pit_loss_path.exists():
        pit_loss = lookup_pit_loss(read_table(cfg.pit_loss_path), circuit, cfg)
    else:
        pit_loss = cfg.default_pit_loss_s

    race_id = str(feat_live["race_id"].iloc[0])
    stint1 = feat_live[feat_live["Stint"] == 1]
    pool = stint1 if not stint1.empty else feat_live
    if driver is None or driver not in set(pool["Driver"]):
        driver = str(pool["Driver"].value_counts().index[0])
    stint_no = int(pool.loc[pool["Driver"] == driver, "Stint"].iloc[0])

    def _predict_fn(stint_df: pd.DataFrame) -> np.ndarray:
        return predict_model(model, stint_df, features)

    replay = simulate_stint_decisions(
        feat_live, race_id, driver, stint_no, _predict_fn, cfg, pit_loss, bundle["deg_prior"]
    )
    replay_path = cfg.reports_dir / f"live_replay_{race_id}_{driver}.png"
    plot_stint_replay(replay, replay_path, title=f"{source} - {driver} Stint {stint_no}")

    stint_rows = feat_live[
        (feat_live["race_id"] == race_id) & (feat_live["Driver"] == driver) & (feat_live["Stint"] == stint_no)
    ].sort_values("LapNumber")
    box_laps = replay.loc[replay["action"] == "BOX", "lap"]
    focus_lap = (
        int(box_laps.iloc[0])
        if not box_laps.empty
        else int(replay["lap"].iloc[min(len(replay) - 1, int(len(replay) * 0.7))])
    )
    focus_idx = int(stint_rows.index[stint_rows["LapNumber"] == focus_lap][0])
    scenario = scenario_from_row(feat_live, focus_idx, model, features, cfg, pit_loss, bundle["deg_prior"])
    rec = recommend(scenario, cfg.window_tolerance_s)
    pit_path = cfg.reports_dir / f"live_pit_{race_id}_{driver}_lap{focus_lap}.png"
    r0 = feat_live.loc[focus_idx]
    plot_recommendation(
        scenario,
        rec,
        pit_path,
        f"LIVE {source} - {driver}, lap {focus_lap}, {r0['Compound']} ({int(r0['TyreLife'])} laps old), "
        f"pit loss {pit_loss:.1f}s [{bundle['name']}]",
    )
    summary_text = f"[{source}] {driver} Stint {stint_no} (lap {focus_lap}): {rec.summary(scenario)}"
    return replay, summary_text, {"replay_chart": replay_path, "pit_chart": pit_path}
