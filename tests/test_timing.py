"""Validate Cartesian replay timing reconstruction."""

import unittest

import numpy as np

from dasl_rb5_sim.recording.replay import resample


class TimingTests(unittest.TestCase):

    def test_interpolation(self):
        """Validate interpolation and clutch transitions."""

        q = np.zeros((2, 7))

        off = (False, False)

        left = (True, False)

        frames = [
            (1.000, q, off),
            (1.030, q + 0.030, left),
            (1.055, q + 0.055, left),
        ]

        out = resample(frames, 0.02)

        np.testing.assert_allclose(
            [r[0] for r in out],
            [0, 0.02, 0.04, 0.06],
        )

        # Verify intermediate joint interpolation.
        np.testing.assert_allclose(
            out[1][1],
            0.02,
        )

        # Verify exact final joint configuration.
        np.testing.assert_allclose(
            out[-1][1],
            0.055,
        )

        # Clutch buttons must remain discrete.
        self.assertEqual(
            [r[2] for r in out],
            [off, off, left, left],
        )

    def test_short_press(self):
        """Reject an unrepresentable clutch transition."""

        q = np.zeros((2, 7))

        off = (False, False)

        with self.assertRaisesRegex(
            ValueError,
            "Clutch",
        ):
            resample(
                [
                    (0, q, off),
                    (0.005, q, (True, False)),
                    (0.010, q, off),
                ],
                0.02,
            )


if __name__ == "__main__":
    unittest.main()
