from __future__ import annotations

import random
from dataclasses import asdict
from typing import Any

import numpy as np

from .config import ConfigurationError, db_to_linear, dbm_to_watt, per_user_values
from .types import (
    Channel,
    IterationRecord,
    OptimizationResult,
    Scenario,
    State,
)


def _system_arrays(config: dict[str, Any], scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    system = config["system"]
    local_max = np.asarray(
        per_user_values(system["local_cpu_max_hz"], scenario.user_count, "local_cpu_max_hz"),
        dtype=float,
    )
    energy_max = np.asarray(
        per_user_values(
            system["local_energy_max_joule"],
            scenario.user_count,
            "local_energy_max_joule",
        ),
        dtype=float,
    )
    return local_max, energy_max


def initialize_variables(
    config: dict[str, Any], scenario: Scenario, channel: Channel
) -> State:
    """Initialize every optimization variable exactly in the paper ranges."""
    system = config["system"]
    local_max, _ = _system_arrays(config, scenario)
    edge_max = float(system["edge_cpu_max_hz"])
    noise_watt = dbm_to_watt(system["noise_power_dbm"])
    pmax = dbm_to_watt(system["tx_power_max_dbm"])
    kmin = db_to_linear(config["snr"]["min_db"])
    kmax = db_to_linear(config["snr"]["max_db"])

    lower_power = kmin * noise_watt / channel.power_gain
    upper_power = np.minimum(pmax, kmax * noise_watt / channel.power_gain)
    infeasible = np.flatnonzero(lower_power > upper_power)
    if infeasible.size:
        details = ", ".join(str(int(index)) for index in infeasible)
        raise ConfigurationError(f"以下 HE 的 SNR/功率约束不可行: {details}")

    relaxed = np.asarray(
        [random.uniform(0.0, 1.0) for _ in range(scenario.task_count)], dtype=float
    )
    local_cpu = np.asarray(
        [random.uniform(limit / 2.0, limit) for limit in local_max], dtype=float
    )
    edge_cpu = random.uniform(edge_max / 2.0, edge_max)
    power = np.asarray(
        [random.uniform(low, high) for low, high in zip(lower_power, upper_power)],
        dtype=float,
    )
    bandwidth = scenario.subtask_counts.astype(float) / float(scenario.task_count)
    state = State(
        relaxed_offloading=relaxed,
        offloading=(relaxed >= float(config["algorithm"]["round_threshold"])).astype(int),
        local_cpu_hz=local_cpu,
        edge_cpu_hz=float(edge_cpu),
        power_watt=power,
        bandwidth_fraction=bandwidth,
    )
    check_state_feasibility(config, scenario, channel, state, check_energy=False)
    return state


def check_state_feasibility(
    config: dict[str, Any],
    scenario: Scenario,
    channel: Channel,
    state: State,
    *,
    check_energy: bool,
) -> None:
    system = config["system"]
    local_max, energy_max = _system_arrays(config, scenario)
    if state.relaxed_offloading.shape != (scenario.task_count,):
        raise ConfigurationError("松弛卸载变量维度错误")
    if np.any((state.relaxed_offloading < 0) | (state.relaxed_offloading > 1)):
        raise ConfigurationError("松弛卸载变量越出 [0,1]")
    if np.any(state.local_cpu_hz <= 0) or np.any(state.local_cpu_hz > local_max):
        raise ConfigurationError("本地 CPU 初始化或更新违反硬件上限")
    if not (0 < state.edge_cpu_hz <= float(system["edge_cpu_max_hz"])):
        raise ConfigurationError("边缘 CPU 初始化或更新违反硬件上限")
    pmax = dbm_to_watt(system["tx_power_max_dbm"])
    snr = channel.power_gain * state.power_watt / dbm_to_watt(system["noise_power_dbm"])
    if np.any(state.power_watt < 0) or np.any(state.power_watt > pmax * (1 + 1e-12)):
        raise ConfigurationError("传输功率违反硬件上限")
    if np.any(snr < db_to_linear(config["snr"]["min_db"]) * (1 - 1e-12)):
        raise ConfigurationError("传输功率违反最小 SNR 约束")
    if np.any(snr > db_to_linear(config["snr"]["max_db"]) * (1 + 1e-12)):
        raise ConfigurationError("传输功率违反最大 SNR 约束")
    caps = scenario.subtask_counts / float(scenario.task_count)
    if np.any(state.bandwidth_fraction < 0) or np.any(state.bandwidth_fraction > caps + 1e-12):
        raise ConfigurationError("带宽份额违反逐设备上限")
    if state.bandwidth_fraction.sum() > 1.0 + 1e-12:
        raise ConfigurationError("带宽份额总和超过 1")
    if check_energy:
        kappa = float(system["cpu_energy_coefficient"])
        selected = state.offloading.astype(bool)
        task_energy = (
            kappa
            * scenario.input_bytes
            * scenario.cycles_per_byte
            * np.square(state.local_cpu_hz[scenario.task_users])
        )
        limits = energy_max[scenario.task_users]
        if np.any(selected & (task_energy > limits * (1 + 1e-12))):
            raise ConfigurationError("本地执行结果违反每子任务能量上限")


def calculate_delays(
    config: dict[str, Any], scenario: Scenario, channel: Channel, state: State
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    system = config["system"]
    snr = (
        channel.power_gain
        * state.power_watt
        / dbm_to_watt(system["noise_power_dbm"])
    )
    rates = (
        state.bandwidth_fraction
        * float(system["bandwidth_hz"])
        / 8.0
        * np.log2(1.0 + snr)
    )
    if np.any(rates <= 0) or np.any(~np.isfinite(rates)):
        raise ConfigurationError("上行字节率必须为有限正数")
    cycles = scenario.input_bytes * scenario.cycles_per_byte
    local = cycles / state.local_cpu_hz[scenario.task_users]
    edge = (
        scenario.input_bytes / rates[scenario.task_users]
        + cycles / state.edge_cpu_hz
    )
    return local, edge, rates


def evaluate_state(
    config: dict[str, Any], scenario: Scenario, channel: Channel, state: State
) -> dict[str, float]:
    local, edge, rates = calculate_delays(config, scenario, channel, state)
    omega = state.offloading.astype(float)
    local_terms = omega * local
    edge_terms = (1.0 - omega) * edge
    kappa = float(config["system"]["cpu_energy_coefficient"])
    local_energy = np.sum(
        omega
        * kappa
        * scenario.input_bytes
        * scenario.cycles_per_byte
        * np.square(state.local_cpu_hz[scenario.task_users])
    )
    transmission_energy = np.sum(
        (1.0 - omega)
        * scenario.input_bytes
        * state.power_watt[scenario.task_users]
        / rates[scenario.task_users]
    )
    return {
        "total_delay_seconds": float(local_terms.sum() + edge_terms.sum()),
        "local_delay_seconds": float(local_terms.sum()),
        "edge_delay_seconds": float(edge_terms.sum()),
        "local_energy_joule": float(local_energy),
        "transmission_energy_joule": float(transmission_energy),
    }


def _relaxed_objective(
    config: dict[str, Any], scenario: Scenario, channel: Channel, state: State
) -> float:
    local, edge, _ = calculate_delays(config, scenario, channel, state)
    omega = state.relaxed_offloading
    return float(np.sum(omega * local + (1.0 - omega) * edge))


def offloading_learning_rate(config: dict[str, Any], outer_iteration: int) -> float:
    """Return eta_n; n is the zero-based outer BCD index from Algorithm 1."""
    algorithm = config["algorithm"]
    milestone_count = sum(
        1 for value in algorithm["milestones"] if outer_iteration >= value
    )
    return (
        float(algorithm["gradient_scale"])
        * float(algorithm["eta0"])
        * float(algorithm["beta"]) ** milestone_count
    )


def projected_offloading_update(
    config: dict[str, Any],
    scenario: Scenario,
    channel: Channel,
    state: State,
    outer_iteration: int,
) -> tuple[int, float, str, int]:
    algorithm = config["algorithm"]
    learning_rate = offloading_learning_rate(config, outer_iteration)
    local, edge, _ = calculate_delays(config, scenario, channel, state)
    gradient = local - edge
    final_change = float("inf")
    stop_reason = "inner_max_iterations"
    iterations = 0
    for inner_iteration in range(1, int(algorithm["inner_max_iterations"]) + 1):
        old = state.relaxed_offloading.copy()
        state.relaxed_offloading = np.clip(old - learning_rate * gradient, 0.0, 1.0)
        final_change = float(np.max(np.abs(state.relaxed_offloading - old)))
        iterations = inner_iteration
        if final_change < float(algorithm["inner_tolerance"]):
            stop_reason = "inner_tolerance"
            break

    state.offloading = (
        state.relaxed_offloading >= float(algorithm["round_threshold"])
    ).astype(int)
    # Algorithm 1 rounds first and then switches choices that are infeasible
    # under the currently fixed local CPU block.
    _, energy_max = _system_arrays(config, scenario)
    kappa = float(config["system"]["cpu_energy_coefficient"])
    current_energy = (
        kappa
        * scenario.input_bytes
        * scenario.cycles_per_byte
        * np.square(state.local_cpu_hz[scenario.task_users])
    )
    infeasible_local = (state.offloading == 1) & (
        current_energy > energy_max[scenario.task_users]
    )
    forced_edge_count = int(infeasible_local.sum())
    state.offloading[infeasible_local] = 0
    return iterations, final_change, stop_reason, forced_edge_count


def closed_form_cpu_update(
    config: dict[str, Any], scenario: Scenario, state: State
) -> None:
    system = config["system"]
    local_max, energy_max = _system_arrays(config, scenario)
    kappa = float(system["cpu_energy_coefficient"])
    for user in range(scenario.user_count):
        selected = (scenario.task_users == user) & (state.offloading == 1)
        if not np.any(selected):
            continue
        limits = np.sqrt(
            energy_max[user]
            / (
                kappa
                * scenario.input_bytes[selected]
                * scenario.cycles_per_byte[selected]
            )
        )
        state.local_cpu_hz[user] = min(local_max[user], float(np.min(limits)))
    state.edge_cpu_hz = float(system["edge_cpu_max_hz"])


def closed_form_power_update(
    config: dict[str, Any], channel: Channel, state: State
) -> None:
    noise_watt = dbm_to_watt(config["system"]["noise_power_dbm"])
    pmax = dbm_to_watt(config["system"]["tx_power_max_dbm"])
    kmax = db_to_linear(config["snr"]["max_db"])
    state.power_watt = np.minimum(pmax, kmax * noise_watt / channel.power_gain)


def closed_form_bandwidth_update(scenario: Scenario, state: State) -> None:
    state.bandwidth_fraction = (
        scenario.subtask_counts.astype(float) / float(scenario.task_count)
    )


def run_home(
    config: dict[str, Any], scenario: Scenario, channel: Channel, initial_state: State
) -> OptimizationResult:
    state = initial_state.copy()
    previous_objective = _relaxed_objective(config, scenario, channel, state)
    records: list[IterationRecord] = []
    stop_reason = "outer_max_iterations"
    for outer in range(int(config["algorithm"]["outer_max_iterations"])):
        inner_count, inner_change, inner_reason, forced = projected_offloading_update(
            config, scenario, channel, state, outer
        )
        closed_form_cpu_update(config, scenario, state)
        closed_form_power_update(config, channel, state)
        closed_form_bandwidth_update(scenario, state)
        check_state_feasibility(config, scenario, channel, state, check_energy=True)
        metrics = evaluate_state(config, scenario, channel, state)
        objective = metrics["total_delay_seconds"]
        difference = abs(objective - previous_objective)
        eta = offloading_learning_rate(config, outer)
        outer_reason = "continue"
        if difference <= float(config["algorithm"]["outer_tolerance_seconds"]):
            stop_reason = "outer_tolerance"
            outer_reason = stop_reason
        elif outer + 1 == int(config["algorithm"]["outer_max_iterations"]):
            outer_reason = stop_reason
        records.append(
            IterationRecord(
                outer_iteration=outer + 1,
                learning_rate=eta,
                inner_iterations=inner_count,
                inner_final_change=inner_change,
                inner_stop_reason=inner_reason,
                objective_seconds=objective,
                total_delay_seconds=objective,
                objective_change_seconds=difference,
                local_task_count=int(state.offloading.sum()),
                edge_task_count=int(scenario.task_count - state.offloading.sum()),
                forced_edge_count=forced,
                offloading_bits="".join(str(int(value)) for value in state.offloading),
                outer_stop_reason=outer_reason,
            )
        )
        previous_objective = objective
        if stop_reason == "outer_tolerance":
            break

    metrics = evaluate_state(config, scenario, channel, state)
    return OptimizationResult(
        method="HOME",
        state=state,
        stop_reason=stop_reason,
        records=records,
        **metrics,
    )


def run_boundary_control(
    method: str,
    config: dict[str, Any],
    scenario: Scenario,
    channel: Channel,
    initial_state: State,
) -> OptimizationResult:
    state = initial_state.copy()
    normalized = method.upper()
    if normalized == "TALC":
        state.offloading = np.ones(scenario.task_count, dtype=int)
        state.relaxed_offloading = state.offloading.astype(float)
    elif normalized == "TAEC":
        state.offloading = np.zeros(scenario.task_count, dtype=int)
        state.relaxed_offloading = state.offloading.astype(float)
    else:
        raise ValueError(f"未知边界控制: {method}")
    closed_form_cpu_update(config, scenario, state)
    closed_form_power_update(config, channel, state)
    closed_form_bandwidth_update(scenario, state)
    check_state_feasibility(config, scenario, channel, state, check_energy=True)
    metrics = evaluate_state(config, scenario, channel, state)
    return OptimizationResult(
        method=normalized,
        state=state,
        stop_reason="boundary_control_closed_form",
        **metrics,
    )


def iteration_as_dict(record: IterationRecord) -> dict[str, Any]:
    return asdict(record)
