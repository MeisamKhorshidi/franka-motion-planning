import unittest

import numpy as np

from benchmark import PLANNERS, build_scene, scene_path
from benchmark_shortcutting import run_trial
from planners import CollisionChecker, VALID_RES, densify, length
from shortcutting import shortcut_path


class MockChecker:
    def __init__(self, valid):
        self.valid = valid
        self.queries = 0

    def edge_valid(self, a, b, resolution):
        self.queries += 1
        return self.valid(a, b)


class ShortcutGeometry(unittest.TestCase):
    def setUp(self):
        self.path = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])

    def test_farthest_first(self):
        optimized, stats = shortcut_path(self.path, MockChecker(lambda a, b: True))
        np.testing.assert_array_equal(optimized, self.path[[0, -1]])
        self.assertEqual(stats["retained_indices"], [0, 3])
        self.assertEqual(stats["accepted_shortcuts"], 1)
        self.assertLess(length(optimized), length(self.path))

    def test_blocked_direct_edge(self):
        check = MockChecker(lambda a, b: not (
            np.array_equal(a, self.path[0]) and np.array_equal(b, self.path[-1])))
        optimized, stats = shortcut_path(self.path, check)
        np.testing.assert_array_equal(optimized, self.path[[0, 2, 3]])
        self.assertEqual(stats["shortcut_queries"], 2)

    def test_no_shortcuts(self):
        optimized, stats = shortcut_path(self.path, MockChecker(lambda a, b: False))
        np.testing.assert_array_equal(optimized, self.path)
        self.assertEqual(stats["accepted_shortcuts"], 0)

    def test_no_improvement_on_straight_line(self):
        path = np.array([[0., 0.], [1., 0.], [2., 0.]])
        optimized, _ = shortcut_path(path, MockChecker(lambda a, b: True))
        np.testing.assert_array_equal(optimized, path)

    def test_invalid_input(self):
        for path in (self.path[:1], self.path * np.nan):
            with self.assertRaises(ValueError):
                shortcut_path(path, MockChecker(lambda a, b: True))


class ShortcutPlanning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.start, cls.goal = build_scene(scene_path(), 30)

    def test_validated_optimization(self):
        for name in PLANNERS:
            with self.subTest(name=name):
                check = CollisionChecker(self.model)
                path, _ = PLANNERS[name](self.start, self.goal, check, 42, 12000)
                optimized, stats = shortcut_path(path, check)
                np.testing.assert_array_equal(optimized[[0, -1]], [self.start, self.goal])
                np.testing.assert_array_equal(optimized, path[stats["retained_indices"]])
                self.assertTrue(all(check.valid(q) for q in densify(optimized, VALID_RES)))
                self.assertLessEqual(length(optimized), length(path) + 1e-10)
                row = run_trial(name, self.model, self.start, self.goal, 42, 12000)
                self.assertEqual(row["status"], "validated")
                self.assertGreaterEqual(row["joint_reduction_pct"], -1e-8)

    def test_budget_exhaustion(self):
        row = run_trial("RRT", self.model, self.start, self.goal, 42, 1)
        self.assertEqual(row["status"], "budget_exhausted")
        self.assertIsNone(row["shortcut_queries"])
