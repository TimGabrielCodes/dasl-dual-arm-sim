"""Validate researcher-defined Cartesian planners."""

import unittest

from unittest.mock import patch

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class Demo:
    """Hold the left follower and track the right leader."""

    def __init__(self, side):
        self.calls = 0
        self.side = side

    def plan(self, state):

        self.calls += 1

        if self.side == "left":
            return state.current_m

        return state.goal_m


class PlannerTests(unittest.TestCase):

    def test_independent(self):
        """Verify independent Cartesian planners."""

        with Simulation(
            workstation=SideBySide(),
            planner_factory=Demo,
        ) as s:

            obs = s.observe()

            q = obs["leader_positions"]

            q[:, 3] -= np.deg2rad(5)

            for _ in range(50):

                self.assertTrue(
                    s.step(q)["accepted"]
                )

            delta = (
                s.observe()["follower_endpoints"]
                - obs["follower_endpoints"]
            )

            mm = np.linalg.norm(
                delta,
                axis=1,
            ) * 1000

            self.assertLess(mm[0], 0.001)
            self.assertGreater(mm[1], 10)

    def test_rollback(self):
        """Rejected movements must preserve planner state."""

        with Simulation(
            planner_factory=Demo
        ) as s:

            q = s.observe()["leader_positions"]

            with patch(
                "dasl_rb5_sim.core.engine.mj.mj_geomDistance",
                return_value=0.01,
            ):

                self.assertFalse(
                    s.step(q)["accepted"]
                )

            self.assertEqual(
                [a.planner.calls for a in s.arms],
                [0, 0],
            )

            self.assertTrue(
                s.recover(q, (True, False))["accepted"]
            )

            self.assertEqual(
                [a.planner.calls for a in s.arms],
                [1, 0],
            )

            s.reset()

            self.assertEqual(
                [a.planner.calls for a in s.arms],
                [0, 0],
            )

    def test_invalid(self):
        """Reject invalid Cartesian planner outputs."""

        with Simulation(
            planner_factory=Demo
        ) as s:

            with patch.object(
                Demo,
                "plan",
                return_value=[np.nan, 0, 0],
            ):

                with self.assertRaises(ValueError):

                    s.step(
                        s.observe()["leader_positions"]
                    )

            self.assertEqual(
                s.data.time,
                0,
            )


if __name__ == "__main__":
    unittest.main()
