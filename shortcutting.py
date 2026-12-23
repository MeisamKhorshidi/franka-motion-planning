"""Greedy farthest-waypoint shortcutting of an already validated joint path."""

import time

import numpy as np

from planners import length

SHORTCUT_RES = np.deg2rad(0.25)


def shortcut_path(path, checker, resolution=SHORTCUT_RES):
    """Return a shorter waypoint subsequence and optimization statistics.

    Adjacent edges are reused from the validated input. Newly proposed
    edges are checked at resolution; the caller must validate the output
    at its desired finer resolution before using it.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or len(path) < 2 or not np.all(np.isfinite(path)):
        raise ValueError("Expected at least two finite joint waypoints")
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Resolution must be positive and finite")
    retained = [0]
    attempts = accepted = 0
    initial_queries = checker.queries
    start_time = time.perf_counter()
    while retained[-1] < len(path) - 1:
        i = retained[-1]
        next_index = i + 1
        for j in range(len(path) - 1, i + 1, -1):
            attempts += 1
            if not checker.edge_valid(path[i], path[j], resolution):
                continue
            if np.linalg.norm(path[j] - path[i]) >= length(path[i:j + 1]) - 1e-10:
                continue
            next_index = j
            accepted += 1
            break
        retained.append(next_index)

    elapsed = time.perf_counter() - start_time
    return path[retained].copy(), {
        "retained_indices": retained,
        "shortcut_attempts": attempts,
        "accepted_shortcuts": accepted,
        "shortcut_queries": checker.queries - initial_queries,
        "shortcut_time_s": elapsed,
    }
