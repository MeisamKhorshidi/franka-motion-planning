"""Generate the README comparison figure and a summary from trial records."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(rows, out):
    metrics = [
        ("collision_queries", "Collision checks", 1, "queries"),
        ("planning_time_s", "Planning time", 1000, "ms"),
        ("joint_length_rad", "Joint path length", 1, "rad"),
    ]
    colors = {"RRT": "#2462aa", "RRT-Connect": "#00816f"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.71, bottom=0.22, wspace=0.32)
    fig.text(
        0.02,
        0.89,
        "Franka FR3   /   Two planners, one blocked motion",
        fontsize=18,
        weight="bold",
        color="#142f48",
    )
    fig.text(0.02, 0.805, "RRT", color=colors["RRT"], weight="bold", fontsize=11)
    fig.text(
        0.075,
        0.805,
        "RRT-Connect",
        color=colors["RRT-Connect"],
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.22, 0.805, "Dots show trials. Horizontal bars mark medians.", color="#4d6478"
    )
    angles = sorted({int(row["angle_deg"]) for row in rows})
    summary = []
    for j, angle in enumerate(angles):
        for name, color in colors.items():
            group = [
                r
                for r in rows
                if r["algorithm"] == name and int(r["angle_deg"]) == angle
            ]
            good = [r for r in group if r["status"] == "validated"]
            item = {
                "angle_deg": angle,
                "planner": name,
                "trials": len(group),
                "validated": len(good),
            }
            for ax, (key, title, scale, units) in zip(axes, metrics):
                sample = good if key == "joint_length_rad" else group
                values = np.array([float(r[key]) * scale for r in sample])
                column = "median_" + (
                    "planning_time_ms" if key == "planning_time_s" else key
                )
                item[column] = None
                if not len(values):
                    continue
                median = np.median(values)
                item[column] = round(float(median), 4)
                x = j + (-0.17 if name == "RRT" else 0.17)
                offsets = (
                    np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0.0]
                )
                ax.scatter(
                    x + np.asarray(offsets),
                    values,
                    s=17,
                    alpha=0.5,
                    color=color,
                    edgecolors="none",
                )
                ax.plot(
                    [x - 0.115, x + 0.115],
                    [median] * 2,
                    lw=3.1,
                    color=color,
                    solid_capstyle="round",
                )
            summary.append(item)
    for ax, (_, title, _, unit) in zip(axes, metrics):
        ax.set_title(
            f"{title} ({unit})", fontsize=11, weight="bold", color="#142f48", pad=10
        )
        ax.set_xticks(range(len(angles)), [f"{a}°" for a in angles])
        ax.set_xlim(-0.48, len(angles) - 0.52)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9e3ea", linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#384f63")
        ax.set_xlabel("Obstacle angle", color="#384f63", labelpad=7)
    fig.text(
        0.02,
        0.025,
        "Checks and time include all attempts. Length includes validated paths only. Timing depends on the machine.",
        fontsize=9,
        color="#4d6478",
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    with (path / "trials.csv").open() as f:
        summarize(list(csv.DictReader(f)), path)
