from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .solver import iteration_as_dict
from .types import Channel, OptimizationResult, Scenario


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(materialized[0].keys()) if materialized else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def result_row(result: OptimizationResult) -> dict[str, Any]:
    return {
        "method": result.method,
        "total_delay_seconds": result.total_delay_seconds,
        "local_delay_seconds": result.local_delay_seconds,
        "edge_delay_seconds": result.edge_delay_seconds,
        "local_energy_joule": result.local_energy_joule,
        "transmission_energy_joule": result.transmission_energy_joule,
        "stop_reason": result.stop_reason,
        "outer_iterations": len(result.records),
    }


def write_run_details(
    output_dir: Path,
    scenario: Scenario,
    channel: Channel,
    results: list[OptimizationResult],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    local = next(result for result in results if result.method == "TALC")
    home = next(result for result in results if result.method == "HOME")
    summary = []
    for result in results:
        row = result_row(result)
        row["improvement_vs_talc_percent"] = (
            (local.total_delay_seconds - result.total_delay_seconds)
            / local.total_delay_seconds
            * 100.0
        )
        summary.append(row)
    write_csv(output_dir / "summary.csv", summary)

    task_rows = []
    for task in range(scenario.task_count):
        task_rows.append(
            {
                "user": int(scenario.task_users[task]),
                "subtask": int(scenario.task_indices[task]),
                "input_bytes": float(scenario.input_bytes[task]),
                "cycles_per_byte": float(scenario.cycles_per_byte[task]),
                "home_offloading_local_1_edge_0": int(home.state.offloading[task]),
                "home_relaxed_offloading": float(home.state.relaxed_offloading[task]),
            }
        )
    write_csv(output_dir / "tasks_and_offloading.csv", task_rows)

    channel_rows = []
    for user in range(scenario.user_count):
        channel_rows.append(
            {
                "user": user,
                "x_m": float(scenario.positions_m[user, 0]),
                "y_m": float(scenario.positions_m[user, 1]),
                "z_m": float(scenario.positions_m[user, 2]),
                "channel_real": float(channel.coefficient[user].real),
                "channel_imag": float(channel.coefficient[user].imag),
                "channel_power_gain": float(channel.power_gain[user]),
            }
        )
    write_csv(output_dir / "channel.csv", channel_rows)
    write_json(
        output_dir / "provenance.json",
        {
            "scenario": scenario.source_metadata,
            "channel_cache": str(channel.cache_path.resolve()),
            "channel_metadata": channel.metadata,
        },
    )
    write_csv(
        output_dir / "convergence.csv",
        [iteration_as_dict(record) for record in home.records],
    )


def comparable_snapshot(results: list[OptimizationResult]) -> str:
    payload = []
    for result in results:
        payload.append(
            {
                "method": result.method,
                "delay": result.total_delay_seconds,
                "local_delay": result.local_delay_seconds,
                "edge_delay": result.edge_delay_seconds,
                "local_energy": result.local_energy_joule,
                "tx_energy": result.transmission_energy_joule,
                "stop": result.stop_reason,
                "offloading": result.state.offloading.tolist(),
                "relaxed": result.state.relaxed_offloading.tolist(),
                "local_cpu": result.state.local_cpu_hz.tolist(),
                "edge_cpu": result.state.edge_cpu_hz,
                "power": result.state.power_watt.tolist(),
                "bandwidth": result.state.bandwidth_fraction.tolist(),
                "records": [iteration_as_dict(record) for record in result.records],
            }
        )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
