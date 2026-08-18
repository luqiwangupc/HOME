from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from home.config import ConfigurationError, audit_config, load_config, resolve_project_path
from home.experiments import (
    execute_once,
    run_all_experiments,
    run_determinism_check,
)
from home.reporting import result_row
from home.scenario import load_scenario


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict HOME paper reproduction entry point")
    parser.add_argument("--config", default="config/home.json", help="Unified JSON configuration")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Report missing or inconsistent configuration")
    audit.add_argument("--users", type=int, default=20)

    run = subparsers.add_parser("run", help="Run HOME, TALC and TAEC for one scenario")
    run.add_argument("--users", type=int, default=20)
    run.add_argument("--output", default=None)

    subparsers.add_parser("all", help="Run all configured sweeps and save raw CSV files")

    deterministic = subparsers.add_parser(
        "determinism", help="Run the same fixed input twice and compare exact outputs"
    )
    deterministic.add_argument("--users", type=int, default=20)
    deterministic.add_argument("--output", default=None)

    subparsers.add_parser("plot", help="Plot existing raw CSV files")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Both generators are seeded at the program entry as required. Individual
    # experiment executions reset the same pair before scenario initialization.
    random.seed(0)
    np.random.seed(0)
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if int(config.get("seed", -1)) != 0:
        raise ConfigurationError("统一配置中的 seed 必须为 0")

    if args.command == "audit":
        blockers = audit_config(config, user_count=args.users)
        try:
            load_scenario(config, args.users)
        except ConfigurationError as error:
            blockers.append(f"场景数据检查失败: {error}")
        print(json.dumps({"ready": not blockers, "blockers": blockers}, ensure_ascii=False, indent=2))
        return 0 if not blockers else 2

    if args.command == "run":
        output = (
            Path(args.output)
            if args.output
            else resolve_project_path(config, config["paths"]["results_dir"])
            / "runs"
            / f"users_{args.users}"
        )
        results = execute_once(config, args.users, output_dir=output)
        print(json.dumps([result_row(result) for result in results], ensure_ascii=False, indent=2))
        return 0

    if args.command == "all":
        output_root = run_all_experiments(config)
        print(str(output_root.resolve()))
        return 0

    if args.command == "determinism":
        output = (
            Path(args.output)
            if args.output
            else resolve_project_path(config, config["paths"]["results_dir"])
            / "determinism.csv"
        )
        identical = run_determinism_check(config, args.users, output)
        print(json.dumps({"identical": identical, "output": str(output.resolve())}, ensure_ascii=False))
        return 0 if identical else 1

    if args.command == "plot":
        script = Path(config["_project_root"]) / "scripts" / "plot_results.py"
        completed = subprocess.run(
            [sys.executable, str(script), "--config", str(Path(args.config).resolve())],
            check=False,
        )
        return int(completed.returncode)
    raise AssertionError(args.command)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConfigurationError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
