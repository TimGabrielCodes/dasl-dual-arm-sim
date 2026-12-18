"""Tests for researcher-provided RB5 kinematics."""

import unittest
from unittest.mock import patch

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.kinematics import DefaultKinematics
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class CustomModel(DefaultKinematics):
    """Use a different finite-difference resolution."""

    def jacobian(self, q, h_deg=5e-5):
        return super().jacobian(q, h_deg)


class Follow:
    """Pass the leader target through unchanged."""

    def __init__(self, side):
        self.side = side

    def plan(self, state):
        return state.goal_m


class KinematicsTests(unittest.TestCase):

    def test_motion(self):

        for layout in (None, SideBySide()):

            with Simulation(
                workstation=layout,
                planner_factory=Follow,
                kinematics_factory=CustomModel,
            ) as sim:

                start = sim.observe()

                q = start["leader_positions"]
                q[:, 3] -= np.deg2rad(5)

                for _ in range(50):
                    self.assertTrue(sim.step(q)["accepted"])

                delta = (
                    sim.observe()["follower_endpoints"]
                    - start["follower_endpoints"]
                )

                self.assertTrue(
                    (np.linalg.norm(delta, axis=1) > 0.01).all()
                )

                self.assertTrue(
                    sim.recover(q, (True, True))["accepted"]
                )

                for _ in range(2):

                    models = [
                        arm.robot.model for arm in sim.arms
                    ]

                    self.assertEqual(
                        [m.side for m in models],
                        ["left", "right"],
                    )

                    self.assertIsNot(models[0], models[1])

                    sim.reset()

    def test_invalid_prediction(self):

        with Simulation(
            kinematics_factory=CustomModel,
        ) as sim:

            q = sim.observe()["leader_positions"]
            before = sim.data.qpos.copy()

            with patch.object(
                CustomModel,
                "predict",
                return_value=np.full(6, np.nan),
            ):
                with self.assertRaises(ValueError):
                    sim.step(q)

            np.testing.assert_array_equal(
                sim.data.qpos,
                before,
            )

            self.assertEqual(sim.data.time, 0)

            self.assertTrue(sim.step(q)["accepted"])


if __name__ == "__main__":
    unittest.main()
