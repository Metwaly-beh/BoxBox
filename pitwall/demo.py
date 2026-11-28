"""Offline demo: synthetic races -> full pipeline -> one pit-lap recommendation."""
from __future__ import annotations


from .config import Config
from .pipeline import build_dataset, recommend_pit, train_models
from .splits import load_split
from .synthetic import make_season
from .tables import read_table, write_table


def run_demo(cfg: Config) -> None:
    raw = make_season(n_races=14, seed=0)
    write_table(raw, cfg.raw_path)
    build_dataset(cfg, raw)
    print(train_models(cfg).round(3).to_string())

    # a mid/late first-stint lap in a held-out race whose next 5 laps are all known (so the chart can show them)
    data = read_table(cfg.dataset_path)
    test_race = load_split(cfg.splits_path)["test"][0]
    d = data[(data["race_id"] == test_race) & (data["Stint"] == 1) & data["y_5"].notna()]
    d = d[d["TyreLife"] >= 0.6 * d.groupby("Driver")["TyreLife"].transform("max")]
    row = d.iloc[len(d) // 2]
    print(recommend_pit(cfg, test_race, row["Driver"], int(row["LapNumber"])))
