"""Single-tree and bidirectional planning for a seven-joint Franka arm."""

import itertools
import time

import mujoco
import numpy as np

STEP_SIZE = 0.25
PLAN_RES = np.deg2rad(0.5)
VALID_RES = np.deg2rad(0.125)
TRAPPED, ADVANCED, REACHED = "TRAPPED", "ADVANCED", "REACHED"


def edge_samples(qa, qb, resolution):
    """Linearly sample a segment with a per-joint angular spacing bound."""
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Resolution must be positive and finite")
    n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / resolution)))
    samples = qa + np.linspace(0, 1, n + 1)[:, None] * (qb - qa)
    samples[0], samples[-1] = qa, qb
    return samples


class CollisionChecker:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.lower = model.jnt_range[:, 0].copy()
        self.upper = model.jnt_range[:, 1].copy()
        self.queries = 0

    def valid(self, q):
        self.queries += 1
        if np.shape(q) != self.lower.shape or not np.all(np.isfinite(q)):
            return False
        if np.any(q < self.lower) or np.any(q > self.upper):
            return False
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        return not any(self.data.contact[i].dist <= 0 for i in range(self.data.ncon))

    def edge_valid(self, qa, qb, resolution=PLAN_RES):
        return all(self.valid(q) for q in edge_samples(qa, qb, resolution))


class Tree:
    def __init__(self, root, name):
        self.nodes = [root.copy()]
        self.parents = [-1]
        self.name = name

    def nearest(self, target):
        distances = np.linalg.norm(np.asarray(self.nodes) - target, axis=1)
        return int(np.argmin(distances))

    def add(self, q, parent):
        self.nodes.append(q.copy())
        self.parents.append(parent)
        return len(self.nodes) - 1

    def branch(self, index):
        result = []
        while index != -1:
            result.append(self.nodes[index])
            index = self.parents[index]
        return result  # meeting node -> root


def extend(tree, target, checker, stats):
    stats["extension_attempts"] += 1
    i = tree.nearest(target)
    q_near = tree.nodes[i]
    delta = target - q_near
    distance = np.linalg.norm(delta)
    if distance == 0:
        return REACHED, i  # already in the tree; do not duplicate
    if distance <= STEP_SIZE:
        q_new = target.copy()
        status = REACHED
    else:
        q_new = q_near + STEP_SIZE * delta / distance
        status = ADVANCED
    if not checker.edge_valid(q_near, q_new):
        return TRAPPED, None
    return status, tree.add(q_new, i)


def connect(tree, target, checker, stats):
    stats["connect_calls"] += 1
    while True:
        status, index = extend(tree, target, checker, stats)
        if status != ADVANCED:
            return status, index


def sample_configuration(rng, opposite_root, low, high, checker):
    u = rng.random()
    if u < 0.15:
        return opposite_root.copy()
    if u < 0.70:
        return rng.uniform(low, high)
    return rng.uniform(checker.lower, checker.upper)


def plan_connect(q_start, q_goal, checker, seed, max_iterations):
    rng = np.random.default_rng(seed)
    start_tree = Tree(q_start, "start")
    goal_tree = Tree(q_goal, "goal")
    active, other = start_tree, goal_tree
    low = np.maximum(np.minimum(q_start, q_goal) - 0.6, checker.lower)
    high = np.minimum(np.maximum(q_start, q_goal) + 0.6, checker.upper)
    stats = {"outer_iterations": 0, "extension_attempts": 0, "connect_calls": 0}
    checker.queries = 0
    t0 = time.perf_counter()
    path = None
    for iteration in range(1, max_iterations + 1):
        stats["outer_iterations"] = iteration
        q_rand = sample_configuration(rng, other.nodes[0], low, high, checker)
        status, i = extend(active, q_rand, checker, stats)
        if status != TRAPPED:
            status_other, j = connect(other, active.nodes[i], checker, stats)
            if status_other == REACHED:
                if active is start_tree:
                    start_index, goal_index = i, j
                else:
                    start_index, goal_index = j, i
                s = start_tree.branch(start_index)
                g = goal_tree.branch(goal_index)
                if not np.array_equal(s[0], g[0]):
                    raise RuntimeError("Meeting nodes do not match exactly.")
                path = np.asarray(s[::-1] + g[1:])
                break
        active, other = other, active
    stats["planning_time_s"] = time.perf_counter() - t0
    stats["collision_queries"] = checker.queries
    stats["accepted_nodes"] = len(start_tree.nodes) + len(goal_tree.nodes) - 2
    return path, stats


def densify(path, resolution):
    pieces = [path[:1]]
    for qa, qb in itertools.pairwise(path):
        pieces.append(edge_samples(qa, qb, resolution)[1:])
    return np.concatenate(pieces, axis=0)


def cartesian_positions(model, path):
    data = mujoco.MjData(model)
    site_id = model.site("attachment_site").id
    points = []
    for q in path:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        points.append(data.site_xpos[site_id].copy())
    return np.asarray(points)


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def plan_rrt(start, goal, checker, seed, max_iterations):
    """Single-tree RRT with a direct goal check within two extension steps."""
    rng = np.random.default_rng(seed)
    tree = Tree(start, "start")
    low = np.maximum(np.minimum(start, goal) - 0.6, checker.lower)
    high = np.minimum(np.maximum(start, goal) + 0.6, checker.upper)
    stats = {
        "outer_iterations": 0,
        "extension_attempts": 0,
        "connect_calls": 0,
        "goal_edge_attempts": 0,
    }
    checker.queries = 0
    t0 = time.perf_counter()
    path = None
    for iteration in range(1, max_iterations + 1):
        stats["outer_iterations"] = iteration
        target = sample_configuration(rng, goal, low, high, checker)
        status, i = extend(tree, target, checker, stats)
        if status == TRAPPED:
            continue
        q = tree.nodes[i]
        distance = np.linalg.norm(goal - q)
        if distance == 0:
            path = np.asarray(tree.branch(i)[::-1])
            break
        if distance <= 2 * STEP_SIZE:
            stats["goal_edge_attempts"] += 1
            if checker.edge_valid(q, goal):
                j = tree.add(goal, i)
                path = np.asarray(tree.branch(j)[::-1])
                break
    stats["planning_time_s"] = time.perf_counter() - t0
    stats["collision_queries"] = checker.queries
    stats["accepted_nodes"] = len(tree.nodes) - 1
    return path, stats
