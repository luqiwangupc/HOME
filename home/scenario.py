from __future__ import annotations

import csv
import hashlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigurationError, resolve_project_path
from .types import Scenario


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kahn_topological_sort(node_count: int, edges: list[tuple[int, int]]) -> tuple[int, ...]:
    adjacency: list[list[int]] = [[] for _ in range(node_count)]
    indegree = [0] * node_count
    for source, target in edges:
        if not (0 <= source < node_count and 0 <= target < node_count):
            raise ConfigurationError(f"DAG 边越界: {(source, target)}")
        adjacency[source].append(target)
        indegree[target] += 1
    queue = deque(index for index, degree in enumerate(indegree) if degree == 0)
    order: list[int] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for target in adjacency[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    if len(order) != node_count:
        raise ConfigurationError("任务依赖图包含环，Kahn 排序失败")
    return tuple(order)


def _read_transposed_csv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.reader(handle)]


def _read_positions(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [[float(value) for value in row] for row in csv.reader(handle) if row]
    positions = np.asarray(rows, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ConfigurationError(f"位置文件必须有三列，当前形状为 {positions.shape}")
    return positions


def load_scenario(config: dict[str, Any], user_count: int) -> Scenario:
    if user_count <= 0:
        raise ConfigurationError("设备数量必须为正整数")
    data_config = config["data"]
    task_path = resolve_project_path(config, data_config["task_file"])
    position_path = resolve_project_path(config, data_config["position_file"])
    rows = _read_transposed_csv(task_path)
    if len(rows) != 5:
        raise ConfigurationError(f"{task_path} 应为五行转置格式，实际为 {len(rows)} 行")

    stored_user_ids = [int(value) for value in rows[0]]
    input_sizes = [float(value) for value in rows[2]]
    legacy_latency = [float(value) for value in rows[3]]
    all_counts = [int(value) for value in rows[4]]
    if len(all_counts) < user_count:
        raise ConfigurationError(f"任务文件只有 {len(all_counts)} 台设备，无法加载 {user_count} 台")
    subtask_counts = np.asarray(all_counts[:user_count], dtype=int)
    if np.any(subtask_counts <= 0):
        raise ConfigurationError("每台设备必须至少有一个子任务")
    total_tasks = int(subtask_counts.sum())
    if min(len(stored_user_ids), len(input_sizes), len(legacy_latency)) < total_tasks:
        raise ConfigurationError("任务文件的逐任务行短于子任务计数之和")

    expected_user_ids = np.repeat(np.arange(user_count, dtype=int), subtask_counts)
    actual_user_ids = np.asarray(stored_user_ids[:total_tasks], dtype=int)
    if not np.array_equal(expected_user_ids, actual_user_ids):
        raise ConfigurationError("user_data.csv 的用户编号与 subtask_counts 不一致")

    scale = float(data_config.get("input_size_scale", 1.0))
    if scale != 1.0:
        raise ConfigurationError(
            "论文把 a_{u,s} 直接定义为字节；input_size_scale 必须为 1，不能保留原代码的 /2048"
        )
    input_bytes = np.asarray(input_sizes[:total_tasks], dtype=float)
    if np.any(~np.isfinite(input_bytes)) or np.any(input_bytes <= 0):
        raise ConfigurationError("任务输入字节必须全部为有限正数")

    positions_per_task = _read_positions(position_path)
    if positions_per_task.shape[0] < total_tasks:
        raise ConfigurationError("位置文件行数少于本场景任务数")
    user_positions: list[np.ndarray] = []
    offset = 0
    for count in subtask_counts:
        group = positions_per_task[offset : offset + int(count)]
        if not np.allclose(group, group[0], rtol=0.0, atol=1e-12):
            raise ConfigurationError("同一设备的子任务坐标不一致，无法确定唯一 HE 位置")
        user_positions.append(group[0])
        offset += int(count)

    task_indices = np.concatenate([np.arange(count, dtype=int) for count in subtask_counts])
    orders: list[tuple[int, ...]] = []
    for count in subtask_counts:
        edges = [(index, index + 1) for index in range(int(count) - 1)]
        orders.append(kahn_topological_sort(int(count), edges))

    cycles = float(config["system"]["cycles_per_byte"])
    scenario_name = f"{data_config['scenario_name']}_u{user_count}"
    return Scenario(
        name=scenario_name,
        user_count=user_count,
        subtask_counts=subtask_counts,
        task_users=expected_user_ids,
        task_indices=task_indices,
        input_bytes=input_bytes,
        cycles_per_byte=np.full(total_tasks, cycles, dtype=float),
        positions_m=np.asarray(user_positions, dtype=float),
        topological_orders=tuple(orders),
        source_metadata={
            "task_file": str(task_path.resolve()),
            "task_file_sha256": sha256_file(task_path),
            "position_file": str(position_path.resolve()),
            "position_file_sha256": sha256_file(position_path),
            "selection": f"first_{user_count}_devices_in_stored_order",
            "input_size_scale": scale,
            "legacy_dataset_latency_ignored": True,
            "legacy_latency_first_n": legacy_latency[:total_tasks],
        },
    )
