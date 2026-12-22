"""Opt-in SideBySide mount variants. No changes to the default scene."""
from dataclasses import dataclass

import numpy as np

from .side_by_side import SideBySide


@dataclass(frozen=True, kw_only=True)
class MountTrial(SideBySide):
    """Twist each base about its own outward +Z axis, in degrees."""

    left_twist_deg: float = 0.0
    right_twist_deg: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite([self.left_twist_deg, self.right_twist_deg]).all():
            raise ValueError("Expected finite mount twists")

    def quaternion(self, side):
        """Base to world, wxyz. Compose the existing pitch with local twist."""
        if side == "left":
            pitch, twist = self.left_pitch, self.left_twist_deg
        elif side == "right":
            pitch, twist = self.right_pitch, self.right_twist_deg
        else:
            raise ValueError("Unknown side")
        p, t = np.deg2rad([pitch, twist]) / 2
        cp, sp = np.cos(p), np.sin(p)
        ct, st = np.cos(t), np.sin(t)
        # Hamilton product q_y(pitch) * q_z(twist)
        return np.array([cp * ct, sp * st, sp * ct, cp * st])

    def rotation(self, side):
        """Planner matrix from the exact quaternion supplied to MuJoCo."""
        w, x, y, z = self.quaternion(side)
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
        ])

    def frame(self, spec, side):
        """Rotate about the mounting center, leaving the translation fixed."""
        frame = spec.worldbody.add_frame(pos=self.position(side).tolist())
        frame.quat = self.quaternion(side).tolist()
        return frame
