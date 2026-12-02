"""Command line: ``python -m pitwall {ingest, build, train, recommend, live, demo}``."""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from .config import Config
from .pipeline import build_dataset, recommend_pit, run_live_replay, train_models


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pitwall")
    p.add_argument("--root", type=Path, default=Path("artifacts"), help="where all outputs go")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="download + cache real F1 races (OpenF1 / FastF1)")
    s.add_argument("--years", type=int, nargs="+", default=[datetime.now().year],
                   help="seasons to download (default: current season)")
    s.add_argument("--telemetry", action="store_true", help="also aggregate FastF1 car telemetry per lap (slower)")
    s.add_argument("--max-races", type=int, default=None,
                   help="optional cap keeping the most recent N completed races")
    s.add_argument("--source", choices=["auto", "openf1", "fastf1"], default="auto",
                   help="data source (auto uses zero-auth OpenF1 / FastF1 fallback)")

    s = sub.add_parser("build", help="clean, fuel-correct, featurise, split")
    s.add_argument("--split-by", choices=["race_id", "circuit"], default="race_id")
    s.add_argument("--chronological", action="store_true", help="split oldest races -> train, newest -> test")

    s = sub.add_parser("train", help="fit baselines + NumPy MLP + DL sequence models; evaluate on test races")
    s.add_argument("--baselines-only", action="store_true", help="train only Persistence, Ridge & XGBoost")
    s.add_argument("--no-dl", action="store_true", help="skip PyTorch 1D-CNN & GRU models")
    s.add_argument("--nn-epochs", type=int, default=80, help="max epochs for the NumPy MLP")
    s.add_argument("--dl-epochs", type=int, default=60, help="max epochs for 1D-CNN / GRU")

    s = sub.add_parser("recommend", help="forecast 5 laps and recommend a pit lap")
    s.add_argument("--race", required=True, help="race_id, e.g. 2024_05")
    s.add_argument("--driver", required=True, help="three-letter code, e.g. VER")
    s.add_argument("--lap", type=int, required=True, help="last completed lap")
    s.add_argument("--model", default=None, help="optional model override (ridge, xgboost, numpy_mlp, seq_cnn, seq_gru)")

    s = sub.add_parser("live", help="fetch the latest real F1 Grand Prix and run a live pit-wall replay")
    s.add_argument("--driver", default=None, help="optional 3-letter driver code (auto-picked if omitted)")
    s.add_argument("--fastf1-only", action="store_true", help="skip OpenF1 and pull latest race via FastF1")

    s = sub.add_parser("demo", help="whole Part 1 + Part 2 pipeline on synthetic races (no network needed)")
    s.add_argument("--baselines-only", action="store_true")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config(root=args.root)

    if args.cmd == "ingest":
        from .ingest import ingest

        ingest(
            cfg,
            tuple(args.years),
            with_telemetry=args.telemetry,
            max_races=args.max_races,
            source=args.source,
        )
    elif args.cmd == "build":
        build_dataset(cfg, split_by=args.split_by, chronological=args.chronological)
    elif args.cmd == "train":
        summary = train_models(
            cfg,
            include_nn=not args.baselines_only,
            include_dl=not (args.baselines_only or args.no_dl),
            nn_epochs=args.nn_epochs,
            dl_epochs=args.dl_epochs,
        )
        print(summary.round(3).to_string())
    elif args.cmd == "recommend":
        print(recommend_pit(cfg, args.race, args.driver, args.lap, model_name=args.model))
    elif args.cmd == "live":
        replay, summary_text, charts = run_live_replay(
            cfg, driver=args.driver, prefer_openf1=not args.fastf1_only
        )
        print(summary_text)
        print(replay.tail(10).to_string(index=False))
        for k, path in charts.items():
            print(f"{k}: {path}")
    elif args.cmd == "demo":
        from .demo import run_demo

        run_demo(cfg, include_nn=not args.baselines_only, include_dl=not args.baselines_only)


if __name__ == "__main__":
    main()
