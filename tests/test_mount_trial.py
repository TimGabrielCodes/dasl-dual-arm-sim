"""Rotation, simulator-frame and Cartesian mapping tests. No controller."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.scenes.mount_trial import MountTrial
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class MountTests(unittest.TestCase):
    def test_unchanged_default(self):
        for pitch in [90., 82., -25.]:
            for side in ("left", "right"):
                args = dict(left_pitch=pitch, right_pitch=-pitch)
                a, b = SideBySide(**args), MountTrial(**args)
                np.testing.assert_allclose(a.rotation(side), b.rotation(side), atol=1e-14)
                np.testing.assert_array_equal(a.position(side), b.position(side))

    def test_connector_and_mount(self):
        rig = MountTrial(left_twist_deg=-90, right_twist_deg=90)
        for side, sign in [("left", 1), ("right", -1)]:
            r = rig.rotation(side)
            np.testing.assert_allclose(r[:, 1], [0, 0, -1], atol=1e-14)
            np.testing.assert_allclose(r[:, 2], [sign, 0, 0], atol=1e-14)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
            self.assertAlmostEqual(np.linalg.det(r), 1.)

    def test_frame_and_mapping(self):
        for rig in [MountTrial(left_twist_deg=-90, right_twist_deg=90),
                    MountTrial(left_pitch=82, right_pitch=-85, left_twist_deg=39)]:
            for side in ("left", "right"):
                spec = NS(worldbody=NS(add_frame=lambda pos: NS(pos=pos)))
                frame = rig.frame(spec, side)
                np.testing.assert_array_equal(frame.pos, rig.position(side))
                q = np.array(frame.quat)
                self.assertAlmostEqual(np.linalg.norm(q), 1.)
                v = q[1:]
                origin = np.array([10., 30., 60.])
                d = np.array([19., 4., -9.])
                rotated = d + 2*np.cross(v, q[0]*d + np.cross(v, d))
                mock = NS(update=lambda angles, raw: origin + rotated)
                hand = MountedLeader(mock, origin, rig.rotation(side))
                np.testing.assert_allclose(hand.update(None, None), origin + d)

    def test_known_flange(self):
        p = np.array([803.747, 214.352, 476.574])
        rig = MountTrial(left_twist_deg=-90)
        np.testing.assert_allclose(rig.rotation("left") @ p, [476.574, -803.747, -214.352])
        np.testing.assert_allclose(rig.rotation("right"), SideBySide().rotation("right"), atol=1e-14)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            MountTrial(left_twist_deg=np.nan)
        with self.assertRaises(ValueError):
            MountTrial().rotation("unknown")


if __name__ == "__main__":
    unittest.main()
