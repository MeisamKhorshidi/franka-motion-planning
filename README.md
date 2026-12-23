# Franka FR3 motion planning

How much does a single random seed tell us about a motion planner? I compared a single-tree RRT with bidirectional RRT-Connect on a seven-joint Franka FR3 in MuJoCo. A sphere blocks the direct route between two joint configurations.

![Kinematic replay of the FR3 moving around the red obstacle](results/replay.gif)

*RRT-Connect, 30° scene, seed 42. The arm follows sampled configurations along the planned path. Playback speed is illustrative.*

## One run can change the story

In the 30° scene, seed 42 favored RRT-Connect on collision checks. It used **702** checks against **1,179** for RRT. Across 20 seeds in that same scene, the median favored RRT, with **405** checks against **597** for RRT-Connect. Moving the obstacle to 40° narrowed the difference and reversed the median ordering again.

Both planners passed finer path validation on all 60 trials each. RRT returned a shorter median joint-space path in all three scenes. These results cover one start–goal pair, three positions of the same sphere and the planner settings below. Other scenes, budgets or sampling choices could change the ranking.

![Collision queries, planning time and joint path length for each obstacle angle](results/comparison.png)

| Obstacle position | Planner | Validated | Median checks | Median joint length (rad) |
|---|---|---:|---:|---:|
| 20° | RRT | 20/20 | 400 | 1.804 |
| 20° | RRT-Connect | 20/20 | 534.5 | 1.977 |
| 30° | RRT | 20/20 | 405 | 1.604 |
| 30° | RRT-Connect | 20/20 | 597 | 1.970 |
| 40° | RRT | 20/20 | 611 | 1.785 |
| 40° | RRT-Connect | 20/20 | 597.5 | 1.976 |

[All 120 trials](results/trials.csv) · [Median results](results/summary.csv) · [Planner implementations](planners.py) · [Tests](tests/test_planning.py)

## Run locally

Tested on Linux with Python 3.12. The first run downloads the [Franka FR3 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_fr3) and caches it. The benchmark runs without a display.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --angles 30 --runs 1 --first-seed 42
```

Run the full experiment and inspect the table. Each run writes to the chosen output folder and replaces previous files of the same name there. The default folder is separate from the checked-in results.

```bash
python benchmark.py --angles 20 30 40 --runs 20 --first-seed 42 --out runs/full
cat runs/full/summary.csv
```

To use an existing Menagerie checkout, pass `--scene /path/to/franka_fr3/scene.xml` to the benchmark or replay. To render the GIF on a headless Linux machine with EGL and FFmpeg installed, run the following command. On a desktop with a working display you can omit the EGL setting.

```bash
MUJOCO_GL=egl python replay.py --angle 30 --seed 42 --out runs/replay.gif
```

## Experiment design

1. **Construct the obstacle.** Set the goal 60° from the home pose on joint 1, leaving all other joints fixed. Place a 45 mm radius sphere at the center of the link 7 collision geometry when joint 1 has moved 20°, 30° or 40°. Confirm that both endpoints are valid and the direct interpolation collides.
2. **Plan.** Sample the opposite root with probability 0.15, a local box with probability 0.55 and the full joint ranges otherwise. The local box expands the start–goal bounds by 0.6 rad per joint, clipped to the limits. Tree extensions take at most 0.25 rad in Euclidean joint distance. RRT tries a final connection within 0.5 rad. RRT-Connect alternates trees and extends the second repeatedly toward the first.
3. **Check edges.** During planning, the largest change in any joint between samples is 0.5°. Each configuration check tests finite values, joint limits and nonpositive contact distances under the model’s collision filters. Recheck the complete output at 0.125° and verify both endpoints. The CSV counts planning and validation queries separately.
4. **Compare.** Run seeds 42–61 at each angle. Warm both algorithms before measurement and alternate their execution order. Equal seeds pair trials, while the algorithms can explore different configurations. Each gets 12,000 outer iterations, which allows different amounts of work. Planning time excludes model construction, final validation and plotting. Timings vary across machines.
5. **Measure.** Sum Euclidean distances between joint waypoints in radians. For Cartesian distance, sum displacements of the attachment site along the finely sampled path in meters. Report effort for every attempt and lengths only for validated paths. The baseline benchmark uses raw paths; shortcutting is evaluated separately below.

## Path shortcutting

A collision-checked RRT path is feasible at the sampling resolution, but its intermediate waypoints may introduce unnecessary detours. I apply greedy farthest-waypoint shortcutting to the validated outputs of both planners. At each retained waypoint, test candidates from the goal backward and accept the first collision-free edge that strictly reduces joint-space distance. Otherwise retain the next original waypoint. The shortcut checks use 0.25° spacing, followed by independent validation of the entire output at 0.125°. Start and goal configurations remain unchanged.

In the 30° scene (RRT, seed 42), the original nine-waypoint path reduces to four waypoints, with joint-space length decreasing from 2.027 to 1.456 rad (28.2%) and attachment-site travel from 0.750 to 0.579 m (22.8%).

![Distributions of length reductions and additional collision-query effort](results/shortcutting/shortcutting.png)

*Dots represent individual trials; horizontal bars mark medians.*

| Obstacle | Planner | Validated after shortcutting | Median joint reduction | Median Cartesian reduction | Median shortcut checks |
|---|---|---:|---:|---:|---:|
| 20° | RRT | 20/20 | 30.1% | 23.3% | 376 |
| 20° | RRT-Connect | 20/20 | 33.8% | 27.1% | 530.5 |
| 30° | RRT | 20/20 | 22.5% | 12.8% | 387.5 |
| 30° | RRT-Connect | 20/20 | 34.7% | 30.1% | 575.5 |
| 40° | RRT | 20/20 | 25.0% | 17.3% | 337.5 |
| 40° | RRT-Connect | 20/20 | 32.6% | 29.0% | 590.5 |

All 120 paths shortened in joint and Cartesian space and passed finer sampled validation. After shortcutting, RRT-Connect had the shorter median joint-space path in each of the three scenes, reversing the raw-path ranking. It also incurred more median shortcut queries in each scene. This trade-off matters when comparing planners as part of an end-to-end pipeline. Percentages are medians of individual paired path reductions, rather than reductions computed from separate medians. The optimizer minimizes joint-space distance; it does not guarantee shorter Cartesian travel or global optimality. The output remains a geometric path, not a time-parameterized trajectory.

```bash
python benchmark_shortcutting.py --angles 20 30 40 --runs 20 --first-seed 42 --out runs/shortcutting
python -m unittest discover -s tests -v
```

[Shortcut implementation](shortcutting.py) · [All paired trials](results/shortcutting/trials.csv) · [Summary](results/shortcutting/summary.csv) · [Tests](tests/test_shortcutting.py)

## Scope

This is a geometric simulation study. Sampled collision checks can miss contact between samples. The replay does not establish dynamic feasibility, torque compliance or hardware safety. A useful next experiment is to hold the collision-query budget fixed and compare multiple start–goal pairs.

This project uses the Franka FR3 model from MuJoCo Menagerie. The model retains its original license.
