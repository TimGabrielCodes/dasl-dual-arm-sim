"""Recovery-aware extension of Taeuk's RB5 safety watches.

All joint angles are in degrees, as required by the upstream Watch.
This module evaluates proposed simulated motion. It never commands
physical robot hardware.
"""

from dataclasses import dataclass

import numpy as np

from dasl_rb5_sim._teleop.safety import Watch


@dataclass(frozen=True)
class RecoveryDecision:
    allowed: bool
    recovering: bool
    reason: str
    current_margins: tuple
    proposed_margins: tuple


class RecoveryWatch(Watch):
    """Preserve upstream safety while supporting bounded recovery."""

    NAMES = ("J5", "shoulder", "J3", "joint limit")

    def __init__(self, safety, tolerance=1e-6):
        super().__init__(safety)
        self.tolerance = tolerance

    def thresholds(self):
        return np.array([
            self.s.j5_stop_deg,
            self.s.shoulder_stop_mm,
            self.s.elbow_stop_deg,
            self.s.joint_limit_stop_deg,
        ], dtype=float)

    def evaluate(self, current_q, proposed_q, model):
        """Evaluate one proposed joint-space motion.

        Normal motion follows upstream Watch.stop_reason().
        Recovery is possible only when all violated margins improve
        and no previously safe margin becomes unsafe.

        The caller must still enforce joint bounds, speed,
        acceleration, collision, and timing constraints.
        """
        current_q = np.asarray(current_q, dtype=float)
        proposed_q = np.asarray(proposed_q, dtype=float)

        if (
            current_q.shape != (6,)
            or proposed_q.shape != (6,)
            or not np.isfinite(current_q).all()
            or not np.isfinite(proposed_q).all()
        ):
            return RecoveryDecision(
                False, False, "invalid joint configuration", (), ()
            )

        before_full = self.margins(current_q, model)
        after_full = self.margins(proposed_q, model)

        before = np.asarray(before_full[:4], dtype=float)
        after = np.asarray(after_full[:4], dtype=float)

        if not np.isfinite(before).all() or not np.isfinite(after).all():
            return RecoveryDecision(
                False, False, "nonfinite safety margin", (), ()
            )

        old = tuple(before.tolist())
        new = tuple(after.tolist())

        if np.allclose(
            current_q, proposed_q, atol=1e-12, rtol=0
        ):
            return RecoveryDecision(
                False, False, "zero joint movement", old, new
            )

        limits = self.thresholds()
        unsafe = before < limits

        # In the normal operating region, defer to Taeuk's
        # original stop policy.
        if not unsafe.any():
            reason = self.stop_reason(after_full)
            return RecoveryDecision(
                reason is None,
                False,
                reason or "normal motion",
                old,
                new,
            )

        # Recovery must improve EVERY currently unsafe margin.
        for index in np.flatnonzero(unsafe):
            if after[index] <= before[index] + self.tolerance:
                return RecoveryDecision(
                    False,
                    False,
                    f"{self.NAMES[index]} recovery not improving",
                    old,
                    new,
                )

        # A previously safe margin must remain safe.
        for index in np.flatnonzero(~unsafe):
            if after[index] < limits[index]:
                return RecoveryDecision(
                    False,
                    False,
                    f"{self.NAMES[index]} would enter stop region",
                    old,
                    new,
                )

        # An already unsafe joint-limit margin must never become
        # negative; the model's hard joint limits remain mandatory.
        if after[3] < 0:
            return RecoveryDecision(
                False, False, "joint limit exceeded", old, new
            )

        return RecoveryDecision(
            True, True, "strictly improving recovery", old, new
        )
