"""Validate repeated recording saves."""

import unittest

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from dasl_rb5_sim.recording.recorder import RecordedSimulation


class RecordingTests(unittest.TestCase):

    def test_partial_save(self):
        """Repeated saves must preserve earlier measurements."""

        with TemporaryDirectory() as folder:

            root = Path(folder)

            with RecordedSimulation(root) as sim:

                q = sim.observe()["leader_positions"]

                self.assertTrue(
                    sim.step(q)["accepted"]
                )

                sim.save_episode()

                old = (
                    root / "episode_001.npz"
                ).read_bytes()

                # Saving again without motion should
                # produce no additional recording.
                sim.save_episode()

                self.assertTrue(
                    sim.step(q)["accepted"]
                )

            self.assertEqual(
                old,
                (root / "episode_001.npz").read_bytes(),
            )

            self.assertEqual(
                len(list(root.glob("*.npz"))),
                2,
            )

            with np.load(
                root / "episode_001_part_002.npz"
            ) as data:

                np.testing.assert_allclose(
                    data["time_s"],
                    [0.02, 0.04],
                )


if __name__ == "__main__":
    unittest.main()
