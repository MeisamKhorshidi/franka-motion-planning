"""Evaluate path shortcutting on the same paired FR3 planning trials."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark import ANGLES, PLANNERS, build_scene, scene_path
from planners import (
    VALID_RES, CollisionChecker, cartesian_positions, densify, length,
)
from shortcutting import shortcut_path


def run_trial(name, model, start, goal, seed, max_iterations):
    checker = CollisionChecker(model)
    path, stats = PLANNERS[name](start, goal, checker, seed, max_iterations)
    row = dict(
        algorithm=name, seed=seed, planning_queries=stats["collision_queries"],
        planning_time_s=stats["planning_time_s"], status="budget_exhausted",
        raw_validation_queries=0, raw_waypoints=None, raw_joint_rad=None,
        raw_cartesian_m=None, shortcut_attempts=None, accepted_shortcuts=None,
        shortcut_queries=None, shortcut_time_s=None, final_validation_queries=0,
        final_waypoints=None, final_joint_rad=None, final_cartesian_m=None,
        joint_reduction_pct=None, cartesian_reduction_pct=None,
        waypoint_reduction_pct=None,
    )
    if path is None:
        return row
    if not np.array_equal(path[[0, -1]], [start, goal]):
        raise RuntimeError("Incorrect planner endpoints")
    raw_dense = densify(path, VALID_RES)
    checker.queries = 0
    valid = all(checker.valid(q) for q in raw_dense)
    row["raw_validation_queries"] = checker.queries
    if not valid:
        row["status"] = "raw_failed_validation"
        return row
    row.update(
        raw_waypoints=len(path), raw_joint_rad=length(path),
        raw_cartesian_m=length(cartesian_positions(model, raw_dense)),
    )
    optimized, shortcut_stats = shortcut_path(path, checker)
    shortcut_stats.pop("retained_indices")
    row.update(shortcut_stats)
    if not np.array_equal(optimized[[0, -1]], [start, goal]):
        raise RuntimeError("Shortcut changed endpoints")
    final_dense = densify(optimized, VALID_RES)
    checker.queries = 0
    valid = all(checker.valid(q) for q in final_dense)
    row["final_validation_queries"] = checker.queries
    if not valid:
        row["status"] = "shortcut_failed_validation"
        return row
    final_joint = length(optimized)
    final_cartesian = length(cartesian_positions(model, final_dense))
    if final_joint > row["raw_joint_rad"] + 1e-10:
        raise RuntimeError("Joint length increased")
    row.update(
        status="validated", final_waypoints=len(optimized),
        final_joint_rad=final_joint, final_cartesian_m=final_cartesian,
        joint_reduction_pct=100 * (1 - final_joint / row["raw_joint_rad"]),
        cartesian_reduction_pct=100 * (1 - final_cartesian / row["raw_cartesian_m"]),
        waypoint_reduction_pct=100 * (1 - len(optimized) / len(path)),
    )
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, out):
    summaries = []
    for angle in sorted({r["angle_deg"] for r in rows}):
        for name in PLANNERS:
            group = [r for r in rows if r["angle_deg"] == angle and r["algorithm"] == name]
            valid = [r for r in group if r["status"] == "validated"]
            summary = dict(angle_deg=angle, algorithm=name, trials=len(group),
                           validated=len(valid))
            for key in ("raw_waypoints", "final_waypoints", "waypoint_reduction_pct",
                        "raw_joint_rad", "final_joint_rad", "joint_reduction_pct",
                        "raw_cartesian_m", "final_cartesian_m", "cartesian_reduction_pct",
                        "shortcut_queries", "shortcut_time_s", "final_validation_queries"):
                source = group if key in ("shortcut_queries", "shortcut_time_s",
                                          "final_validation_queries") else valid
                values = [r[key] for r in source if r[key] is not None]
                summary["median_" + key] = float(np.median(values)) if values else None
            summaries.append(summary)
    write_csv(out / "summary.csv", summaries)
    plot_results(rows, out / "shortcutting.png")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    colors = {"RRT": "#2464a0", "RRT-Connect": "#008578"}
    angles = sorted({r["angle_deg"] for r in rows})
    rng = np.random.default_rng(123)
    for ax, key, title, units in zip(
        axes,
        ("joint_reduction_pct", "cartesian_reduction_pct", "shortcut_queries"),
        ("Joint-space length reduction", "Cartesian length reduction", "Additional shortcut effort"),
        ("Reduction (%)", "Reduction (%)", "Collision queries"),
    ):
        for i, angle in enumerate(angles):
            for j, name in enumerate(PLANNERS):
                group = [r for r in rows if r["angle_deg"] == angle and r["algorithm"] == name
                         and r[key] is not None and (key == "shortcut_queries" or r["status"] == "validated")]
                values = [r[key] for r in group]
                if not values:
                    continue
                center = i + (j - 0.5) * 0.35
                ax.scatter(center + rng.uniform(-0.09, 0.09, len(values)), values,
                           color=colors[name], alpha=0.5, s=21)
                ax.hlines(np.median(values), center - 0.12, center + 0.12,
                          color=colors[name], lw=4, label=name if i == 0 else None)
        ax.axhline(0, color="#87949d", lw=0.8)
        ax.set_xticks(range(len(angles)), [f"{a}°" for a in angles])
        ax.set(xlabel="Obstacle angle", ylabel=units, title=title)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("Franka FR3  /  Greedy shortcutting of planned paths", fontweight="bold",
                 fontsize=15)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=int, default=20)
    cli.add_argument("--first-seed", type=int, default=42)
    cli.add_argument("--max-iterations", type=int, default=12000)
    cli.add_argument("--angles", type=int, nargs="+", default=ANGLES, choices=ANGLES)
    cli.add_argument("--scene", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/shortcutting"))
    args = cli.parse_args()
    if min(args.runs, args.max_iterations) < 1 or args.first_seed < 0:
        cli.error("Use positive runs/iterations and a nonnegative first seed")
    if len(set(args.angles)) != len(args.angles):
        cli.error("Use unique angles")
    rows = []
    for angle in args.angles:
        model, start, goal = build_scene(scene_path(args.scene), angle)
        for name in PLANNERS:
            run_trial(name, model, start, goal, args.first_seed, args.max_iterations)
        for i in range(args.runs):
            for name in list(PLANNERS) if i % 2 == 0 else list(reversed(PLANNERS)):
                row = run_trial(name, model, start, goal, args.first_seed + i, args.max_iterations)
                rows.append(dict(angle_deg=angle, iteration_limit=args.max_iterations, **row))
                print(angle, row["seed"], name, row["status"],
                      f"joint reduction: {row['joint_reduction_pct']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "trials.csv", rows)
    summarize(rows, args.out)


if __name__ == "__main__":
    main()
