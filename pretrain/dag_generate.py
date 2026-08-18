"""Deterministic sequential DAG helpers used by the HOME model."""

from __future__ import annotations

from home.scenario import kahn_topological_sort


def generate_sequential_dag(num_vertices: int) -> dict[int, list[int]]:
    if num_vertices <= 0:
        raise ValueError("num_vertices must be positive")
    return {
        vertex: ([vertex + 1] if vertex + 1 < num_vertices else [])
        for vertex in range(num_vertices)
    }


def topological_order(graph: dict[int, list[int]]) -> tuple[int, ...]:
    edges = [(source, target) for source, targets in graph.items() for target in targets]
    return kahn_topological_sort(len(graph), edges)


__all__ = ["generate_sequential_dag", "topological_order"]
