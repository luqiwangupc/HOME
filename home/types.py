from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    user_count: int
    subtask_counts: np.ndarray
    task_users: np.ndarray
    task_indices: np.ndarray
    input_bytes: np.ndarray
    cycles_per_byte: np.ndarray
    positions_m: np.ndarray
    topological_orders: tuple[tuple[int, ...], ...]
    source_metadata: dict[str, Any]

    @property
    def task_count(self) -> int:
        return int(self.input_bytes.size)


@dataclass(frozen=True)
class Channel:
    coefficient: np.ndarray
    power_gain: np.ndarray
    cache_path: Path
    metadata: dict[str, Any]


@dataclass
class State:
    relaxed_offloading: np.ndarray
    offloading: np.ndarray
    local_cpu_hz: np.ndarray
    edge_cpu_hz: float
    power_watt: np.ndarray
    bandwidth_fraction: np.ndarray

    def copy(self) -> "State":
        return State(
            relaxed_offloading=self.relaxed_offloading.copy(),
            offloading=self.offloading.copy(),
            local_cpu_hz=self.local_cpu_hz.copy(),
            edge_cpu_hz=float(self.edge_cpu_hz),
            power_watt=self.power_watt.copy(),
            bandwidth_fraction=self.bandwidth_fraction.copy(),
        )


@dataclass
class IterationRecord:
    outer_iteration: int
    learning_rate: float
    inner_iterations: int
    inner_final_change: float
    inner_stop_reason: str
    objective_seconds: float
    total_delay_seconds: float
    objective_change_seconds: float | None
    local_task_count: int
    edge_task_count: int
    forced_edge_count: int
    offloading_bits: str
    outer_stop_reason: str = "continue"


@dataclass
class OptimizationResult:
    method: str
    state: State
    total_delay_seconds: float
    local_delay_seconds: float
    edge_delay_seconds: float
    transmission_energy_joule: float
    local_energy_joule: float
    stop_reason: str
    records: list[IterationRecord] = field(default_factory=list)
