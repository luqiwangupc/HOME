from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from home.config import load_config, resolve_project_path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_grouped(
    csv_path: Path,
    output_path: Path,
    x_key: str,
    x_label: str,
    title: str,
) -> None:
    rows = read_rows(csv_path)
    methods = sorted({row["method"] for row in rows})
    fig, axis = plt.subplots(figsize=(5.4, 3.6))
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        selected.sort(key=lambda row: float(row[x_key]))
        axis.plot(
            [float(row[x_key]) for row in selected],
            [float(row["total_delay_seconds"]) for row in selected],
            marker="o",
            label=method,
        )
    axis.set_xlabel(x_label)
    axis.set_ylabel("Total processing delay (s)")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/home.json")
    args = parser.parse_args()
    config = load_config(args.config)
    results = resolve_project_path(config, config["paths"]["results_dir"])
    figures = results / "figures"
    plots = [
        ("execution_policy.csv", "user_count", "Number of household devices", "Execution policy"),
        ("bandwidth_sweep.csv", "value", "Bandwidth (Hz)", "Bandwidth sensitivity"),
        ("power_sweep.csv", "value", "Power limit (dBm)", "Power sensitivity"),
        ("local_cpu_sweep.csv", "value", "Local CPU limit (Hz)", "Local CPU sensitivity"),
        ("complexity_sweep.csv", "value", "Cycles per byte", "Task complexity"),
    ]
    for filename, x_key, x_label, title in plots:
        source = results / filename
        if source.exists():
            plot_grouped(source, figures / filename.replace(".csv", ".pdf"), x_key, x_label, title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
