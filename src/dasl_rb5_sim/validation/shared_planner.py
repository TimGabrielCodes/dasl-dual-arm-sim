"""Simulation-only experiment: sphere boundary tolerance in the envelope check.

The physical DualEnvelope.candidate rejects any sample with |TCP - home| > travel,
strictly. plan_step clamps the target to exactly the sphere, and the linearised
joint increment can land a few micrometres outside it. That rejection latches the
physical stream until the clutch is released.

This subclass only changes the sphere test by a tolerance, and only in the offline
replay. DualEnvelope itself, and the physical scripts, are unchanged. A physical
change would need explicit approval.
"""

import numpy as np

from dasl_rb5_sim.safety.dual_envelope import DualEnvelope


class ToleranceEnvelope(DualEnvelope):
    """Same checks as DualEnvelope, sphere test allowed boundary_tol_mm over."""

    def candidate(self, q_deg, side, dq_deg):
        info = super().candidate(q_deg, side, dq_deg)
        if info["envelope"] is None:
            return info
        tol = float(getattr(self, "boundary_tol_mm", 0.0))
        if tol <= 0.0:
            return info
        q = {s: np.asarray(q_deg[s], dtype=float) for s in ("left", "right")}
        dq = np.asarray(dq_deg, dtype=float)
        excess = max(
            np.linalg.norm(self.fk(side, q[side] + f * dq) - self.home_tcp[side]) - self.travel_mm
            for f in np.linspace(0.0, 1.0, 6)
        )
        joint_excess = max(
            np.max(np.abs(q[side] + f * dq - self.home_deg[side])) - self.joint_travel_deg
            for f in np.linspace(0.0, 1.0, 6)
        )
        if excess <= tol and joint_excess <= 0.0:
            info["envelope"] = None
        return info
