"""Regression tests for centralized controller recovery."""

import unittest

from unittest.mock import patch

import numpy as np

from dasl_rb5_sim.analysis.cartesian import (
    CartesianSimulation,
)

from dasl_rb5_sim.scenes.side_by_side import SideBySide

from dasl_rb5_sim.inputs.rby1 import drive


class RecoveryTests(unittest.TestCase):

    def test_retry(self):
        """Verify recovery on flat and mounted configurations."""

        for rig in (None, SideBySide()):

            with (
                self.subTest(rig=rig),
                CartesianSimulation(workstation=rig) as s,
            ):

                home = s.observe()["leader_positions"]

                target = home.copy()

                target[0, 3] -= 0.05

                # Establish a non-home configuration.
                for _ in range(12):

                    self.assertTrue(
                        s.step(target)["accepted"]
                    )

                pose = s.data.qpos.copy()

                arms = s.arms
                t = s.data.time
                n = len(s.samples)

                # Inject a temporary collision violation.
                with patch(
                    "dasl_rb5_sim.core.engine.mj.mj_geomDistance",
                    return_value=0.01,
                ):

                    self.assertFalse(
                        s.step(home)["accepted"]
                    )

                    self.assertFalse(
                        s.recover(
                            home,
                            (False, True),
                        )["accepted"]
                    )

                # Rejection must preserve accepted state.
                self.assertIs(s.arms, arms)

                self.assertEqual(s.data.time, t)

                self.assertEqual(len(s.samples), n)

                np.testing.assert_array_equal(
                    s.data.qpos,
                    pose,
                )

                # Recover at the held position.
                self.assertTrue(
                    s.recover(target)["accepted"]
                )

                np.testing.assert_allclose(
                    s.data.qpos,
                    pose,
                    atol=1e-10,
                )

                self.assertEqual(
                    len(s.samples),
                    n + 1,
                )

                self.assertAlmostEqual(
                    s.data.time,
                    t + s.dt,
                )

                self.assertTrue(
                    s.step(home)["accepted"]
                )

    def test_release_before_retry(self):
        """Require released handles after physical rejection."""

        with CartesianSimulation(
            workstation=SideBySide()
        ) as s:

            q = s.observe()["leader_positions"]

            off = (False, False)

            frames = [
                (q, off),
                (q + 10, off),
                (q, (True, False)),
                (q, off),
            ]

            # Emulate incoming physical measurements.
            with patch.object(
                s,
                "is_running",
                side_effect=lambda: bool(frames),
            ):

                drive(
                    s,
                    lambda: frames.pop(0),
                )

            self.assertAlmostEqual(
                s.data.time,
                2 * s.dt,
            )

            self.assertEqual(
                tuple(s.enabled),
                off,
            )


if __name__ == "__main__":
    unittest.main()
