"""Command line:  python -m pitwall {ingest, build, train, recommend, demo}"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import Config
from .pipeline import build_dataset, recommend_pit, train_models


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pitwall")
    p.add_argument("--root", type=Path, default=Path("artifacts"), help="where all outputs go")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="download + cache races with FastF1")
    s.add_argument("--years", type=int, nargs="+", default=[2023, 2024])
    s.add_argument("--telemetry", action="store_true", help="also aggregate car telemetry per lap (slower)")
    sub.add_parser("build", help="clean, fuel-correct, featurise, split")
    sub.add_parser("train", help="fit baselines, evaluate on test races, write error analysis")
    s = sub.add_parser("recommend", help="forecast 5 laps and recommend a pit lap")
    s.add_argument("--race", required=True, help="race_id, e.g. 2024_05")
    s.add_argument("--driver", required=True, help="three-letter code, e.g. VER")
    s.add_argument("--lap", type=int, required=True, help="last completed lap")
    sub.add_parser("demo", help="whole pipeline on synthetic races (no network needed)")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config(root=args.root)

    if args.cmd == "ingest":
        from .ingest import ingest
        ingest(cfg, tuple(args.years), args.telemetry)
    elif args.cmd == "build":
        build_dataset(cfg)
    elif args.cmd == "train":
        print(train_models(cfg).round(3).to_string())
    elif args.cmd == "recommend":
        print(recommend_pit(cfg, args.race, args.driver, args.lap))
    elif args.cmd == "demo":
        from .demo import run_demo
        run_demo(cfg)


if __name__ == "__main__":
    main()
