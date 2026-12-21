"""Run with python -m unittest discover -s tests -v."""

import unittest

import numpy as np

from benchmark import ANGLES, PLANNERS, build_scene, run_one, scene_path
from planners import VALID_RES, CollisionChecker, densify, edge_samples, length


class Geometry(unittest.TestCase):
    def test_edge_spacing_and_endpoints(self):
        a = np.zeros(7)
        b = np.linspace(-1, 1, 7)
        edge = edge_samples(a, b, 0.08)
        np.testing.assert_array_equal(edge[[0, -1]], [a, b])
        self.assertLessEqual(abs(np.diff(edge, axis=0)).max(), 0.08 + 1e-12)

    def test_bad_resolution(self):
        for step in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                edge_samples(np.zeros(7), np.ones(7), step)

    def test_length_and_join(self):
        path = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
        dense = densify(path, 0.1)
        self.assertAlmostEqual(length(dense), 7.0)
        self.assertEqual(np.sum(np.all(dense == path[1], axis=1)), 1)


class Planning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.start, cls.goal = build_scene(scene_path(), 30)

    def test_obstruction(self):
        for angle in ANGLES:
            with self.subTest(angle=angle):
                model, start, goal = build_scene(scene_path(), angle)
                check = CollisionChecker(model)
                self.assertTrue(check.valid(start) and check.valid(goal))
                self.assertFalse(check.edge_valid(start, goal))

    def test_bad_configuration(self):
        check = CollisionChecker(self.model)
        for q in (np.full(7, np.nan), check.upper + 1, self.start[:-1]):
            self.assertFalse(check.valid(q))

    def test_solution_and_repeatability(self):
        for name, plan in PLANNERS.items():
            with self.subTest(name=name):
                check = CollisionChecker(self.model)
                path, stats = plan(self.start, self.goal, check, 42, 12000)
                self.assertIsNotNone(path)
                np.testing.assert_array_equal(path[[0, -1]], [self.start, self.goal])
                self.assertTrue(all(check.valid(q) for q in densify(path, VALID_RES)))
                repeat, again = plan(self.start, self.goal, check, 42, 12000)
                np.testing.assert_array_equal(path, repeat)
                self.assertEqual(stats["collision_queries"], again["collision_queries"])

    def test_budget_exhaustion_is_reported(self):
        for name in PLANNERS:
            row = run_one(name, self.model, self.start, self.goal, 42, 1)
            self.assertEqual(row["status"], "budget_exhausted")
            self.assertIsNone(row["joint_length_rad"])
