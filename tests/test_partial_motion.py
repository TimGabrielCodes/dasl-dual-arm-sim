"""Regression tests for bounded partial-motion recovery."""

import unittest
from unittest.mock import patch

import numpy as np

from dasl_rb5_sim.core.engine import Simulation


class PartialMotionTests(unittest.TestCase):

    def setUp(self):
        self.sim = Simulation()
        self.sim.partial_motion = True

    def test_full_motion_is_accepted(self):
        target = self.sim.observe()["leader_positions"].copy()
        target[0, 0] += np.deg2rad(1.0)

        result = self.sim.step(target)

        self.assertTrue(result["accepted"])
        self.assertFalse(result["limited"])
        self.assertEqual(result["motion_fraction"], 1.0)

    def test_partial_motion_at_boundary(self):
        start = self.sim.current.copy()
        target = np.deg2rad(start.copy())
        target[0, 0] += np.deg2rad(1.0)

        # Mock a recoverable safety boundary halfway through
        # the rate-limited command.
        max_step = 20.0 * self.sim.dt
        boundary = start[0, 0] + max_step * 0.5

        original = self.sim._evaluate_candidate

        def evaluate(candidate, clutches, *, reanchor=False):
            if candidate[0, 0] > boundary:
                return None, None, 0.01, "Synthetic boundary"

            return original(
                candidate,
                clutches,
                reanchor=reanchor,
            )

        with patch.object(
            self.sim,
            "_evaluate_candidate",
            side_effect=evaluate,
        ):
            result = self.sim.step(target)

        self.assertTrue(result["accepted"])
        self.assertTrue(result["limited"])
        self.assertGreater(result["motion_fraction"], 0.0)
        self.assertLessEqual(result["motion_fraction"], 0.5)
        self.assertEqual(
            result["limit_reason"],
            "Synthetic boundary",
        )

    def test_no_progress_preserves_state(self):
        start = self.sim.current.copy()
        previous_arms = self.sim.arms
        previous_time = self.sim.data.time
        previous_qpos = self.sim.data.qpos.copy()

        target = np.deg2rad(start.copy())
        target[0, 0] += np.deg2rad(1.0)

        original = self.sim._evaluate_candidate

        def evaluate(candidate, clutches, *, reanchor=False):
            if not np.array_equal(candidate, start):
                return None, None, 0.01, "Synthetic hold"

            return original(
                candidate,
                clutches,
                reanchor=reanchor,
            )

        with patch.object(
            self.sim,
            "_evaluate_candidate",
            side_effect=evaluate,
        ):
            result = self.sim.step(target)

        self.assertFalse(result["accepted"])
        self.assertEqual(result["motion_fraction"], 0.0)
        self.assertIs(self.sim.arms, previous_arms)
        self.assertEqual(self.sim.data.time, previous_time)

        np.testing.assert_array_equal(
            self.sim.data.qpos,
            previous_qpos,
        )

    def test_reversal_from_boundary(self):
        start = self.sim.current.copy()

        target = np.deg2rad(start.copy())
        target[0, 0] += np.deg2rad(1.0)

        boundary = start[0, 0] + 0.1
        original = self.sim._evaluate_candidate

        def evaluate(candidate, clutches, *, reanchor=False):
            if candidate[0, 0] > boundary:
                return None, None, 0.01, "Synthetic boundary"

            return original(
                candidate,
                clutches,
                reanchor=reanchor,
            )

        with patch.object(
            self.sim,
            "_evaluate_candidate",
            side_effect=evaluate,
        ):
            for _ in range(10):
                self.sim.step(target)

            boundary_pose = self.sim.current.copy()

            retreat = np.deg2rad(start.copy())
            result = self.sim.step(retreat)

        self.assertTrue(result["accepted"])
        self.assertLess(
            self.sim.current[0, 0],
            boundary_pose[0, 0],
        )


if __name__ == "__main__":
    unittest.main()
