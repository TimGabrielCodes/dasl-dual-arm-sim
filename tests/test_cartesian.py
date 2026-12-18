"""Validate Cartesian measurements and recording."""

import unittest

import numpy as np

from dasl_rb5_sim.analysis.cartesian import (
    CartesianSimulation,
    cartesian_metrics,
)


class CartesianTests(unittest.TestCase):

    def test_round_trip(self):
        """Validate a known Cartesian round trip."""

        xyz = np.zeros((3, 2, 3))

        # Travel 5 mm outward and 5 mm back.
        xyz[1, 0] = [0.003, 0.004, 0]

        metrics = cartesian_metrics(xyz)

        np.testing.assert_allclose(
            metrics["length_mm"],
            [10, 0],
        )

        np.testing.assert_allclose(
            metrics["excursion_mm"],
            [5, 0],
        )

        np.testing.assert_allclose(
            metrics["displacement_mm"],
            [0, 0],
        )

    def test_recording(self):
        """Record accepted simulation states only."""

        with CartesianSimulation() as sim:

            q = sim.observe()["leader_positions"]

            self.assertTrue(
                sim.step(q)["accepted"]
            )

            self.assertFalse(
                sim.step(q + 10)["accepted"]
            )

            # Initial configuration and one accepted frame.
            self.assertEqual(
                len(sim.samples),
                2,
            )

            # Verify analytical FK agreement.
            self.assertLess(
                np.max(sim.errors),
                0.01,
            )

            # Reset must begin a fresh trajectory.
            sim.reset()

            self.assertEqual(
                len(sim.samples),
                1,
            )


if __name__ == "__main__":
    unittest.main()
