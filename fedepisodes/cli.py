"""Command-line interface: ``fedepisodes run`` and ``fedepisodes init-config``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import yaml

from .report import RunConfig, export_csv, export_json, load_config, render_markdown, run


def _cmd_init_config(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        print(f"refusing to overwrite existing {path} (use --force)", file=sys.stderr)
        return 1
    config = RunConfig()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)
    print(f"wrote default config to {path}")
    print("edit it, then run: fedepisodes run --config " + str(path))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.seed is not None:
        config.seed = args.seed
    if args.device is not None:
        config.device = args.device
    if args.rounds is not None:
        config.n_rounds = args.rounds
    if args.strategy is not None:
        config.strategy = args.strategy
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    config.validate()

    result = run(config)
    out = Path(config.output_dir)
    json_path = out / "results.json"
    csv_path = out / "rounds.csv"
    export_json(result, str(json_path))
    export_csv(result, str(csv_path))
    print(render_markdown(result))
    print(f"\nfull trajectories: {json_path}")
    print(f"per-round table:   {csv_path}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fedepisodes",
        description=(
            "Federated, continual, few-shot learning simulation and "
            "benchmarking harness."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init-config", help="write a default YAML config")
    init_p.add_argument("--path", default="fedepisodes_config.yaml")
    init_p.add_argument("--force", action="store_true")
    init_p.set_defaults(func=_cmd_init_config)

    run_p = sub.add_parser("run", help="run one seeded benchmark")
    run_p.add_argument("--config", required=True, help="path to a YAML config")
    run_p.add_argument("--output-dir", default=None)
    run_p.add_argument("--seed", type=int, default=None)
    run_p.add_argument("--device", default=None)
    run_p.add_argument("--rounds", type=int, default=None)
    run_p.add_argument(
        "--strategy",
        default=None,
        choices=["fedavg", "fedprox", "reptile", "local"],
    )
    run_p.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
