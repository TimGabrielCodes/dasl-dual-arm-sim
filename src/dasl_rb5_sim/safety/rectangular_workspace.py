"""Rectangular workspace in workstation (world) coordinates, shared by the simulation
experiment and the physical transmission-disabled path."""

from __future__ import annotations

import numpy as np

RECT_HALF_MM = (150.0, 150.0, 50.0)  # world X (left/right), Y (forward/back), Z (up/down)

# From LEADER_TO_WORLD: +X is left, -Y is forward, +Z is up.
AXIS_LABELS = {
    (0, +1): "left", (0, -1): "right",
    (1, +1): "backward", (1, -1): "forward",
    (2, +1): "up", (2, -1): "down",
}
AXIS_NAMES = ("X", "Y", "Z")


class RectangularRange:
    """Axis-aligned box in workstation (world) coordinates, centred on a home TCP.

    Positions are in robot-base mm, as the planner uses them. rotation is the
    rig's local-to-world matrix for this follower (world = R @ base), so the box
    is defined in workstation axes and follows the connector-down mounting.
    """

    def __init__(self, origin_base, rotation, half_mm=RECT_HALF_MM):
        self.origin = np.asarray(origin_base, dtype=float).copy()
        self.R = np.asarray(rotation, dtype=float).copy()
        self.half = np.asarray(half_mm, dtype=float).copy()
        if not (np.allclose(self.R.T @ self.R, np.eye(3))
                and np.isclose(np.linalg.det(self.R), 1.0)):
            raise ValueError("mounting rotation must be a proper rotation")

    def world_offset(self, p):
        return self.R @ (np.asarray(p, dtype=float) - self.origin)

    def clamp(self, p):
        """Nearest point inside the box along each world axis (planner's cyl.clamp)."""
        d = self.world_offset(p)
        return self.origin + self.R.T @ np.clip(d, -self.half, self.half)

    def violations(self, p, tol_mm=0.0):
        """Human-readable reasons for each world axis beyond its limit."""
        d = self.world_offset(p)
        out = []
        for i in range(3):
            if abs(d[i]) > self.half[i] + tol_mm:
                label = AXIS_LABELS[(i, 1 if d[i] > 0 else -1)]
                out.append(
                    f"workspace rectangular {AXIS_NAMES[i]} axis ({label}) "
                    f"{d[i]:+.2f} mm, limit +/-{self.half[i]:.0f} mm"
                )
        return out


class CombinedWorkspace:
    """Physical workspace: the commissioning sphere, then the rectangular box.

    The sphere is applied first. When the sphere lies inside the box (25 mm inside
    +/-150/+/-50 mm), the box never changes a point the sphere has already clamped,
    so the result equals the physical application's ApprovedRange exactly. The box
    is a documented, independent restriction, not an expansion.
    """

    def __init__(self, origin_base, rotation, travel_mm, half_mm=RECT_HALF_MM):
        from dasl_rb5_sim.safety.dual_envelope import ApprovedRange

        if float(travel_mm) > min(half_mm):
            raise ValueError("sphere must lie inside the box for this combination")
        self.sphere = ApprovedRange(origin_base, travel_mm)
        self.box = RectangularRange(origin_base, rotation, half_mm)

    def clamp(self, p):
        return self.box.clamp(self.sphere.clamp(p))
