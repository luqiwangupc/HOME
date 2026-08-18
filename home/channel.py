from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigurationError, resolve_project_path
from .scenario import sha256_file
from .types import Channel, Scenario


CHANNEL_CACHE_VERSION = 1


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _channel_metadata(config: dict[str, Any], scenario: Scenario) -> dict[str, Any]:
    channel = config["channel"]
    return {
        "cache_version": CHANNEL_CACHE_VERSION,
        "seed": int(config["seed"]),
        "scenario_name": scenario.name,
        "user_count": scenario.user_count,
        "subtask_counts": scenario.subtask_counts.tolist(),
        "positions_m": scenario.positions_m.tolist(),
        "task_file_sha256": scenario.source_metadata["task_file_sha256"],
        "position_file_sha256": scenario.source_metadata["position_file_sha256"],
        "model": "scalar_rician_quasi_static",
        "path_loss_at_1m_linear": float(channel["path_loss_at_1m_linear"]),
        "path_loss_exponent": float(channel["path_loss_exponent"]),
        "rician_factor": float(channel["rician_factor"]),
        "edge_position_m": [float(value) for value in channel["edge_position_m"]],
        "los_component": [1.0, 0.0],
        "nlos_component": "circular_complex_gaussian_unit_variance",
    }


def _cache_path(config: dict[str, Any], metadata: dict[str, Any]) -> Path:
    digest = hashlib.sha256(_canonical(metadata).encode("utf-8")).hexdigest()[:16]
    cache_dir = resolve_project_path(config, config["paths"]["channel_cache_dir"])
    return cache_dir / f"{metadata['scenario_name']}_{digest}.json"


def _generate_channel(config: dict[str, Any], scenario: Scenario) -> np.ndarray:
    channel = config["channel"]
    edge = np.asarray(channel["edge_position_m"], dtype=float)
    distances = np.linalg.norm(scenario.positions_m - edge[None, :], axis=1)
    if np.any(distances <= 0):
        raise ConfigurationError("HE 与 ES 距离必须大于零")
    path_gain = np.sqrt(
        float(channel["path_loss_at_1m_linear"])
        / np.power(distances, float(channel["path_loss_exponent"]))
    )
    rician = float(channel["rician_factor"])
    nlos = (
        np.random.normal(size=scenario.user_count)
        + 1j * np.random.normal(size=scenario.user_count)
    ) / np.sqrt(2.0)
    return path_gain * (
        np.sqrt(rician / (rician + 1.0))
        + np.sqrt(1.0 / (rician + 1.0)) * nlos
    )


def load_or_create_channel(config: dict[str, Any], scenario: Scenario) -> Channel:
    metadata = _channel_metadata(config, scenario)
    cache_path = _cache_path(config, metadata)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if _canonical(payload.get("metadata")) != _canonical(metadata):
            raise ConfigurationError(f"信道缓存配置不匹配，拒绝加载: {cache_path}")
        real = np.asarray(payload.get("channel_real"), dtype=float)
        imag = np.asarray(payload.get("channel_imag"), dtype=float)
        if real.shape != (scenario.user_count,) or imag.shape != (scenario.user_count,):
            raise ConfigurationError(f"信道缓存维度错误: {cache_path}")
        values = {"channel_real": real.tolist(), "channel_imag": imag.tolist()}
        values_hash = hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest()
        if values_hash != payload.get("channel_values_sha256"):
            raise ConfigurationError(f"信道缓存数据校验失败: {cache_path}")
        coefficient = real + 1j * imag
        actual_hash = sha256_file(cache_path)
        metadata = dict(metadata, cache_file_sha256=actual_hash)
    else:
        coefficient = _generate_channel(config, scenario)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        values = {
            "channel_real": coefficient.real.tolist(),
            "channel_imag": coefficient.imag.tolist(),
        }
        payload = {
            "metadata": metadata,
            **values,
            "channel_values_sha256": hashlib.sha256(
                _canonical(values).encode("utf-8")
            ).hexdigest(),
        }
        # Atomic replacement prevents a partial cache from being consumed.
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(cache_path)
        metadata = dict(metadata, cache_file_sha256=sha256_file(cache_path))

    power_gain = np.abs(coefficient) ** 2
    if np.any(~np.isfinite(power_gain)) or np.any(power_gain <= 0):
        raise ConfigurationError("生成或加载的信道增益必须为有限正数")
    return Channel(
        coefficient=coefficient,
        power_gain=power_gain,
        cache_path=cache_path,
        metadata=metadata,
    )
