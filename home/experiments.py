from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np

from .channel import load_or_create_channel
from .config import require_valid_config, resolve_project_path
from .reporting import comparable_snapshot, result_row, write_csv, write_run_details
from .scenario import load_scenario
from .solver import initialize_variables, run_boundary_control, run_home
from .types import OptimizationResult


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def execute_once(
    config: dict[str, Any],
    user_count: int,
    *,
    output_dir: Path | None = None,
) -> list[OptimizationResult]:
    require_valid_config(config, user_count=user_count)
    set_all_seeds(int(config["seed"]))
    scenario = load_scenario(config, user_count)
    channel = load_or_create_channel(config, scenario)
    initial_state = initialize_variables(config, scenario, channel)
    results = [
        run_home(config, scenario, channel, initial_state),
        run_boundary_control("TALC", config, scenario, channel, initial_state),
        run_boundary_control("TAEC", config, scenario, channel, initial_state),
    ]
    if output_dir is not None:
        write_run_details(output_dir, scenario, channel, results)
    return results


def _policy_rows(config: dict[str, Any], output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for user_count in config["experiments"]["user_counts"]:
        run_dir = output_root / "runs" / f"users_{int(user_count)}"
        results = execute_once(config, int(user_count), output_dir=run_dir)
        local = next(result for result in results if result.method == "TALC")
        for result in results:
            row = result_row(result)
            row.update(
                {
                    "user_count": int(user_count),
                    "improvement_vs_talc_percent": (
                        (local.total_delay_seconds - result.total_delay_seconds)
                        / local.total_delay_seconds
                        * 100.0
                    ),
                }
            )
            rows.append(row)
    return rows


def _numeric_sweep(
    config: dict[str, Any],
    output_root: Path,
    *,
    name: str,
    values: list[float],
    section: str,
    key: str,
    user_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in values:
        variant = copy.deepcopy(config)
        variant[section][key] = value
        results = execute_once(variant, user_count)
        for result in results:
            row = result_row(result)
            row.update({"sweep": name, "value": value, "user_count": user_count})
            rows.append(row)
    return rows


def _subtask_sweep(
    config: dict[str, Any], output_root: Path, user_count: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, task_file in config["experiments"]["subtask_task_files"].items():
        variant = copy.deepcopy(config)
        variant["data"]["task_file"] = task_file
        variant["data"]["scenario_name"] = f"stored_{label}_subtasks"
        results = execute_once(variant, user_count)
        for result in results:
            row = result_row(result)
            row.update({"subtask_setting": label, "user_count": user_count})
            rows.append(row)
    return rows


def run_all_experiments(config: dict[str, Any]) -> Path:
    output_root = resolve_project_path(config, config["paths"]["results_dir"])
    output_root.mkdir(parents=True, exist_ok=True)
    policy = _policy_rows(config, output_root)
    write_csv(output_root / "execution_policy.csv", policy)

    default_users = int(config["experiments"]["default_user_count"])
    convergence_rows: list[dict[str, Any]] = []
    for user_count in config["experiments"]["user_counts"]:
        results = execute_once(config, int(user_count))
        home = next(result for result in results if result.method == "HOME")
        for record in home.records:
            convergence_rows.append(
                {
                    "user_count": int(user_count),
                    "outer_iteration": record.outer_iteration,
                    "objective_seconds": record.objective_seconds,
                    "objective_change_seconds": record.objective_change_seconds,
                    "learning_rate": record.learning_rate,
                    "inner_iterations": record.inner_iterations,
                    "stop_reason": record.outer_stop_reason,
                }
            )
    write_csv(output_root / "convergence_by_user_count.csv", convergence_rows)
    write_csv(
        output_root / "home_convergence.csv",
        [row for row in convergence_rows if row["user_count"] == default_users],
    )

    sweep_specs = [
        (
            "bandwidth_hz",
            [float(value) * 1e6 for value in config["experiments"]["bandwidth_mhz"]],
            "system",
            "bandwidth_hz",
            "bandwidth_sweep.csv",
        ),
        (
            "tx_power_max_dbm",
            [float(value) for value in config["experiments"]["tx_power_max_dbm"]],
            "system",
            "tx_power_max_dbm",
            "power_sweep.csv",
        ),
        (
            "local_cpu_max_hz",
            [float(value) * 1e9 for value in config["experiments"]["local_cpu_max_ghz"]],
            "system",
            "local_cpu_max_hz",
            "local_cpu_sweep.csv",
        ),
        (
            "cycles_per_byte",
            [float(value) for value in config["experiments"]["cycles_per_byte"]],
            "system",
            "cycles_per_byte",
            "complexity_sweep.csv",
        ),
    ]
    for name, values, section, key, filename in sweep_specs:
        rows = _numeric_sweep(
            config,
            output_root,
            name=name,
            values=values,
            section=section,
            key=key,
            user_count=default_users,
        )
        write_csv(output_root / filename, rows)

    write_csv(
        output_root / "subtask_sweep.csv",
        _subtask_sweep(config, output_root, default_users),
    )
    return output_root


def run_determinism_check(
    config: dict[str, Any], user_count: int, output_path: Path
) -> bool:
    first = execute_once(config, user_count)
    second = execute_once(config, user_count)
    first_snapshot = comparable_snapshot(first)
    second_snapshot = comparable_snapshot(second)
    identical = first_snapshot == second_snapshot
    rows = []
    for run_number, results in ((1, first), (2, second)):
        for result in results:
            rows.append(
                {
                    "run": run_number,
                    "method": result.method,
                    "total_delay_seconds": result.total_delay_seconds,
                    "stop_reason": result.stop_reason,
                    "outer_iterations": len(result.records),
                    "exactly_identical_across_runs": identical,
                }
            )
    write_csv(output_path, rows)
    return identical
