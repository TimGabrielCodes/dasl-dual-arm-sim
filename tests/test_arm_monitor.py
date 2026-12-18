"""Regression tests for RB5 self-collision monitoring."""

import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class CollisionTests(unittest.TestCase):

    def test_folded_elbows(self):
        """Detect actual geometric interference on both arms."""

        with Simulation(workstation=SideBySide()) as sim:

            self.assertEqual(
                len(sim.arm_monitor.pairs),
                30,
            )

            for side, angle in (
                ("left", -165),
                ("right", 165),
            ):

                # Use independent trial data.
                trial = mj.MjData(sim.model)

                trial.qpos[:] = sim.data.qpos

                trial.joint(
                    side + "_elbow"
                ).qpos[0] = np.deg2rad(angle)

                mj.mj_forward(sim.model, trial)

                reason = sim.arm_monitor.violation(trial)

                self.assertIn(
                    f"{side}_link2 / {side}_link4",
                    reason,
                )

    def test_extra_rule(self):
        """Verify that research-specific restrictions are applied."""

        def rule(distance):

            if distance(
                "left_link2",
                "left_link4",
            ) < 0.3:

                return "Elbow margin"

        with self.assertRaisesRegex(
            ValueError,
            "Elbow margin",
        ):

            Simulation(
                workstation=SideBySide(),
                collision_monitor=rule,
            )

    def test_rollback(self):
        """Verify rejection, state preservation and recovery."""

        with Simulation(
            collision_monitor=lambda distance: None,
        ) as sim:

            q = sim.observe()["leader_positions"]

            q[:, 3] -= 0.05

            before = sim.data.qpos.copy()

            with patch.object(
                sim.arm_monitor,
                "extra",
                return_value="Held",
            ):

                result = sim.step(q)

                self.assertFalse(result["accepted"])

                self.assertEqual(
                    result["reason"],
                    "Held",
                )

            np.testing.assert_array_equal(
                sim.data.qpos,
                before,
            )

            self.assertEqual(sim.data.time, 0)

            self.assertTrue(
                sim.recover(q)["accepted"]
            )


if __name__ == "__main__":
    unittest.main()
