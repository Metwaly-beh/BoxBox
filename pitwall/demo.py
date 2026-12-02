"""Offline demo: synthetic races -> full Part 1 + Part 2 pipeline -> pit recommendation."""
from __future__ import annotations

from .config import Config
from .pipeline import build_dataset, recommend_pit, train_models
from .splits import load_split
from .synthetic import make_season
from .tables import read_table, write_table


def run_demo(
    cfg: Config,
    include_nn: bool = True,
    include_dl: bool = True,
    nn_epochs: int = 35,
    dl_epochs: int = 25,
) -> None:
    """Run the full pipeline end-to-end on synthetic races (zero network needed)."""
    raw = make_season(n_races=14, seed=0)
    write_table(raw, cfg.raw_path)
    build_dataset(cfg, raw)
    summary = train_models(
        cfg,
        include_nn=include_nn,
        include_dl=include_dl,
        nn_epochs=nn_epochs,
        dl_epochs=dl_epochs,
    )
    print(summary.round(3).to_string())

    race, driver, lap = pick_example(cfg)
    print(recommend_pit(cfg, race, driver, lap))


def pick_example(cfg: Config) -> tuple[str, str, int]:
    """Select a mid/late first-stint lap in a held-out race with all 5 future laps known."""
    data = read_table(cfg.dataset_path)
    if data.empty:
        raise ValueError("the dataset is empty; run build_dataset() first")
    test_races = load_split(cfg.splits_path)["test"]
    test_race = test_races[0] if test_races else data["race_id"].iloc[0]
    in_race = data[data["race_id"] == test_race]
    full_target = f"y_{cfg.horizon}"

    d = in_race[(in_race["Stint"] == 1) & in_race[full_target].notna()]
    if not d.empty:
        d = d[d["TyreLife"] >= 0.6 * d.groupby("Driver")["TyreLife"].transform("max")]
    if d.empty:
        d = in_race[in_race[full_target].notna()]
    if d.empty:
        d = in_race
    if d.empty:
        raise ValueError(f"no usable laps in {test_race}")
    row = d.iloc[len(d) // 2]
    return str(test_race), str(row["Driver"]), int(row["LapNumber"])
