from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from home.channel import load_or_create_channel
from home.config import ConfigurationError
from home.reporting import comparable_snapshot
from home.solver import (
    closed_form_bandwidth_update,
    closed_form_cpu_update,
    closed_form_power_update,
    initialize_variables,
    offloading_learning_rate,
    run_boundary_control,
    run_home,
)
from home.types import Channel, Scenario


def fixture_config() -> dict:
    return {
        "seed": 0,
        "algorithm": {
            "eta0": 0.01,
            "beta": 0.9,
            "milestones": [5, 10, 15, 20, 25],
            "gradient_scale": 1e7,
            "inner_max_iterations": 60,
            "inner_tolerance": 1e-2,
            "outer_max_iterations": 30,
            "outer_tolerance_seconds": 1e-3,
            "round_threshold": 0.5,
        },
        "system": {
            "bandwidth_hz": 30e6,
            "cycles_per_byte": 750.0,
            "local_cpu_max_hz": 5e8,
            "edge_cpu_max_hz": 3e9,
            "cpu_energy_coefficient": 1e-26,
            "tx_power_max_dbm": 10.0,
            "noise_power_dbm": -102.0,
            # This is an isolated numerical test fixture, not a paper setting.
            "local_energy_max_joule": [1.0, 1.0],
        },
        "snr": {"min_db": 10.0, "max_db": 40.0},
    }


def fixture_scenario() -> Scenario:
    return Scenario(
        name="unit_test_only",
        user_count=2,
        subtask_counts=np.asarray([2, 1]),
        task_users=np.asarray([0, 0, 1]),
        task_indices=np.asarray([0, 1, 0]),
        input_bytes=np.asarray([100_000.0, 200_000.0, 150_000.0]),
        cycles_per_byte=np.full(3, 750.0),
        positions_m=np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        topological_orders=((0, 1), (0,)),
        source_metadata={"task_file_sha256": "task-hash", "position_file_sha256": "position-hash"},
    )


def fixture_channel() -> Channel:
    coefficient = np.asarray([1e-3 + 0j, 8e-4 + 1e-4j])
    return Channel(
        coefficient=coefficient,
        power_gain=np.abs(coefficient) ** 2,
        cache_path=Path("unit-test-cache-not-written.json"),
        metadata={},
    )


class HomeSolverTests(unittest.TestCase):
    def test_paper_milestone_learning_rate(self) -> None:
        config = fixture_config()
        expected_counts = {0: 0, 4: 0, 5: 1, 10: 2, 15: 3, 20: 4, 25: 5, 29: 5}
        for outer, count in expected_counts.items():
            self.assertAlmostEqual(
                offloading_learning_rate(config, outer),
                1e7 * 0.01 * (0.9 ** count),
            )

    def test_closed_form_blocks(self) -> None:
        config = fixture_config()
        scenario = fixture_scenario()
        channel = fixture_channel()
        random.seed(0)
        np.random.seed(0)
        state = initialize_variables(config, scenario, channel)
        state.offloading[:] = np.asarray([1, 1, 0])
        closed_form_cpu_update(config, scenario, state)
        closed_form_power_update(config, channel, state)
        closed_form_bandwidth_update(scenario, state)
        self.assertAlmostEqual(state.edge_cpu_hz, 3e9)
        np.testing.assert_allclose(state.bandwidth_fraction, [2 / 3, 1 / 3])
        expected_power = np.minimum(
            0.01,
            1e4 * (10 ** ((-102.0 - 30.0) / 10.0)) / channel.power_gain,
        )
        np.testing.assert_allclose(state.power_watt, expected_power)

    def test_exact_determinism(self) -> None:
        config = fixture_config()
        scenario = fixture_scenario()
        channel = fixture_channel()

        snapshots = []
        for _ in range(2):
            random.seed(0)
            np.random.seed(0)
            initial = initialize_variables(config, scenario, channel)
            results = [
                run_home(config, scenario, channel, initial),
                run_boundary_control("TALC", config, scenario, channel, initial),
                run_boundary_control("TAEC", config, scenario, channel, initial),
            ]
            snapshots.append(comparable_snapshot(results))
        self.assertEqual(snapshots[0], snapshots[1])

    def test_channel_cache_is_reused_and_validated(self) -> None:
        config = fixture_config()
        scenario = fixture_scenario()
        config["channel"] = {
            "path_loss_at_1m_linear": 0.001,
            "path_loss_exponent": 2.0,
            "rician_factor": 5.0,
            "edge_position_m": [0.0, 0.0, 3.0],
        }
        with tempfile.TemporaryDirectory() as directory:
            config["paths"] = {"channel_cache_dir": directory}
            config["_project_root"] = directory
            np.random.seed(0)
            first = load_or_create_channel(config, scenario)
            np.random.seed(12345)
            second = load_or_create_channel(config, scenario)
            np.testing.assert_array_equal(first.coefficient, second.coefficient)
            with first.cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            payload["channel_real"][0] += 1.0
            with first.cache_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            with self.assertRaises(ConfigurationError):
                load_or_create_channel(config, scenario)


if __name__ == "__main__":
    unittest.main()
