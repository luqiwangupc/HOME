from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when a paper-required value is absent or inconsistent."""


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(config_path.parent.parent)
    return config


def dbm_to_watt(value_dbm: float) -> float:
    return 10.0 ** ((float(value_dbm) - 30.0) / 10.0)


def db_to_linear(value_db: float) -> float:
    return 10.0 ** (float(value_db) / 10.0)


def resolve_project_path(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_project_root"]) / path


def _positive(name: str, value: Any, blockers: list[str]) -> None:
    if value is None:
        blockers.append(f"{name} 未提供")
    elif not isinstance(value, (int, float)) or value <= 0:
        blockers.append(f"{name} 必须为正数，当前为 {value!r}")


def audit_config(config: dict[str, Any], user_count: int | None = None) -> list[str]:
    blockers: list[str] = []
    algorithm = config.get("algorithm", {})
    expected = {
        "eta0": 0.01,
        "beta": 0.9,
        "milestones": [5, 10, 15, 20, 25],
        "gradient_scale": 1e7,
        "inner_max_iterations": 60,
        "inner_tolerance": 1e-2,
        "outer_max_iterations": 30,
        "outer_tolerance_seconds": 1e-3,
        "round_threshold": 0.5,
    }
    for key, required in expected.items():
        if algorithm.get(key) != required:
            blockers.append(
                f"algorithm.{key} 必须等于论文值 {required!r}，当前为 {algorithm.get(key)!r}"
            )

    system = config.get("system", {})
    for key in (
        "bandwidth_hz",
        "cycles_per_byte",
        "local_cpu_max_hz",
        "edge_cpu_max_hz",
        "cpu_energy_coefficient",
    ):
        _positive(f"system.{key}", system.get(key), blockers)
    for key in ("tx_power_max_dbm", "noise_power_dbm"):
        value = system.get(key)
        if value is None or not isinstance(value, (int, float)):
            blockers.append(f"system.{key} 必须是明确的 dBm 数值")

    energy = system.get("local_energy_max_joule")
    if energy is None:
        blockers.append(
            "system.local_energy_max_joule 需要作者确认：论文和原代码均无可确认的每设备本地能量上限"
        )
    elif isinstance(energy, list):
        if user_count is not None and len(energy) < user_count:
            blockers.append(
                f"system.local_energy_max_joule 只有 {len(energy)} 项，少于 {user_count} 台设备"
            )
        for index, value in enumerate(energy):
            _positive(f"system.local_energy_max_joule[{index}]", value, blockers)
    else:
        _positive("system.local_energy_max_joule", energy, blockers)

    channel = config.get("channel", {})
    for key in ("path_loss_at_1m_linear", "path_loss_exponent", "rician_factor"):
        _positive(f"channel.{key}", channel.get(key), blockers)
    position = channel.get("edge_position_m")
    if position is None:
        blockers.append(
            "channel.edge_position_m 需要作者确认：原代码同时出现 5 m 和 40 m 高度"
        )
    elif (
        not isinstance(position, list)
        or len(position) != 3
        or any(not isinstance(value, (int, float)) for value in position)
    ):
        blockers.append("channel.edge_position_m 必须是 [x,y,z] 三元素数组")

    snr = config.get("snr", {})
    if snr.get("min_db") != 10:
        blockers.append("snr.min_db 必须等于论文值 10 dB")
    if snr.get("max_db") != 40:
        blockers.append("snr.max_db 必须等于论文值 40 dB")

    if config.get("seed") != 0:
        blockers.append("seed 必须等于 0")
    return blockers


def require_valid_config(config: dict[str, Any], user_count: int | None = None) -> None:
    blockers = audit_config(config, user_count=user_count)
    if blockers:
        raise ConfigurationError("配置未通过论文一致性检查:\n- " + "\n- ".join(blockers))


def per_user_values(value: float | list[float], count: int, name: str) -> list[float]:
    if isinstance(value, list):
        if len(value) < count:
            raise ConfigurationError(f"{name} 数量不足: {len(value)} < {count}")
        return [float(item) for item in value[:count]]
    return [float(value)] * count
