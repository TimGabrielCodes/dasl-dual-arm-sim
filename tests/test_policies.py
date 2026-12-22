"""Regression tests for simulation policies."""

import unittest

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.policies import Action, policy_step


class PolicyTests(unittest.TestCase):

    def test_clutches(self):
        """Verify independent follower control."""

        with Simulation() as sim:

            start = sim.observe()

            q = start["leader_positions"].copy()
            q[:, 3] -= np.deg2rad(5)

            for _ in range(50):

                result = policy_step(
                    sim,
                    lambda obs: Action(q, (False, True)),
                )

                self.assertTrue(result["accepted"])

            delta = (
                sim.observe()["follower_endpoints"]
                - start["follower_endpoints"]
            )

            self.assertLess(
                np.linalg.norm(delta[0]),
                1e-6,
            )

            self.assertGreater(
                np.linalg.norm(delta[1]),
                0.01,
            )

    def test_recovery(self):
        """Verify rejection and recovery without reset."""

        with Simulation() as sim:

            before = sim.data.qpos.copy()

            def invalid(obs):
                obs["leader_positions"][0, 0] = 10

                return Action(obs["leader_positions"])

            self.assertFalse(
                policy_step(sim, invalid)["accepted"]
            )

            np.testing.assert_array_equal(
                sim.data.qpos,
                before,
            )

            self.assertEqual(sim.data.time, 0)

            result = policy_step(
                sim,
                lambda obs: Action(obs["leader_positions"]),
                recover=True,
            )

            self.assertTrue(result["accepted"])

            self.assertAlmostEqual(
                sim.data.time,
                sim.dt,
            )

    def test_bad_actions(self):
        """Reject invalid and non-finite policy outputs."""

        with Simulation() as sim:

            with self.assertRaises(TypeError):
                policy_step(sim, lambda obs: None)

            with self.assertRaises(ValueError):
                policy_step(
                    sim,
                    lambda obs: Action(
                        np.full((2, 7), np.nan)
                    ),
                )

            self.assertEqual(sim.data.time, 0)


if __name__ == "__main__":
    unittest.main()
