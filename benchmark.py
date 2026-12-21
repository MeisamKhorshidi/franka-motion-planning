"""Compare paired seeds at three obstacle locations in a MuJoCo FR3 scene."""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

from planners import (
    VALID_RES,
    CollisionChecker,
    cartesian_positions,
    densify,
    length,
    plan_connect,
    plan_rrt,
)

PLANNERS = {"RRT": plan_rrt, "RRT-Connect": plan_connect}
ANGLES = (20, 30, 40)
RADIUS = 0.045


def scene_path(local=None):
    if local is not None:
        return Path(local).expanduser().resolve()
    import mujoco_menagerie

    return mujoco_menagerie.get("franka_fr3").path() / "scene.xml"


def build_scene(xml, angle):
    """Block the straight interpolation at a known wrist configuration."""
    spec = mujoco.MjSpec.from_file(str(xml))
    base = spec.compile()
    if (
        base.nq != 7
        or base.nv != 7
        or base.njnt != 7
        or not np.array_equal(base.jnt_qposadr, np.arange(7))
        or not np.all(base.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        or not np.all(base.jnt_limited)
    ):
        raise ValueError("Expected the seven limited hinge joints of a bare FR3")
    start = base.key("home").qpos.copy()
    goal = start.copy()
    goal[0] += np.deg2rad(60)
    data = mujoco.MjData(base)
    data.qpos[:] = start
    data.qpos[0] += np.deg2rad(angle)
    mujoco.mj_forward(base, data)
    center = data.geom("fr3_link7_collision").xpos.copy()
    spec.worldbody.add_geom(
        name="obstacle",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=center,
        size=[RADIUS, 0, 0],
        rgba=[0.9, 0.15, 0.15, 1],
        contype=1,
        conaffinity=1,
    )
    model = spec.compile()
    check = CollisionChecker(model)
    if not (check.valid(start) and check.valid(goal)):
        raise ValueError("Start or goal is in collision or outside joint limits")
    if check.edge_valid(start, goal, VALID_RES):
        raise ValueError("The direct path must be obstructed")
    return model, start, goal


def run_one(name, model, start, goal, seed, max_iterations):
    checker = CollisionChecker(model)
    path, stats = PLANNERS[name](start, goal, checker, seed, max_iterations)
    row = {"algorithm": name, "seed": seed, **stats}
    row.setdefault("goal_edge_attempts", 0)
    row.update(
        status="budget_exhausted",
        validation_queries=0,
        waypoints=None,
        joint_length_rad=None,
        cartesian_length_m=None,
    )
    if path is None:
        return row
    if not (np.array_equal(path[0], start) and np.array_equal(path[-1], goal)):
        raise RuntimeError("Incorrect path endpoints")
    dense = densify(path, VALID_RES)
    checker.queries = 0
    valid = all(checker.valid(q) for q in dense)
    row["validation_queries"] = checker.queries
    if not valid:
        row["status"] = "failed_validation"
        return row
    row.update(
        status="validated",
        waypoints=len(path),
        joint_length_rad=length(path),
        cartesian_length_m=length(cartesian_positions(model, dense)),
    )
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--runs", type=int, default=20, help="seeds per angle, per planner"
    )
    cli.add_argument("--first-seed", type=int, default=42)
    cli.add_argument("--max-iterations", type=int, default=12000)
    cli.add_argument("--angles", type=int, nargs="+", choices=ANGLES, default=ANGLES)
    cli.add_argument("--scene", type=Path, help="local Menagerie franka_fr3/scene.xml")
    cli.add_argument("--out", type=Path, default=Path("runs"))
    args = cli.parse_args()
    if min(args.runs, args.max_iterations) < 1 or args.first_seed < 0:
        cli.error("Use positive runs/iterations and a nonnegative first seed")
    if len(set(args.angles)) != len(args.angles):
        cli.error("Use unique angles")
    xml = scene_path(args.scene)
    rows = []
    for angle in args.angles:
        model, start, goal = build_scene(xml, angle)
        # Warm each planner once. Alternate run order within each scene.
        for name in PLANNERS:
            run_one(name, model, start, goal, args.first_seed, args.max_iterations)
        for i in range(args.runs):
            seed = args.first_seed + i
            for name in list(PLANNERS) if i % 2 == 0 else list(reversed(PLANNERS)):
                result = run_one(name, model, start, goal, seed, args.max_iterations)
                rows.append(
                    dict(angle_deg=angle, iteration_limit=args.max_iterations, **result)
                )
                print(
                    f"{angle} deg  seed={seed}  {name:11}  {result['status']:18} "
                    f"{result['collision_queries']:5} queries",
                    flush=True,
                )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from report import summarize

    summarize(rows, args.out)


if __name__ == "__main__":
    main()
