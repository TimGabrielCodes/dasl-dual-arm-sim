"""CB06 physical follower command boundary.

Validates planned joint targets against fresh physical measurements.

NO HARDWARE COMMAND TRANSMISSION IS IMPLEMENTED.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class CommandDecision:
    side: str
    accepted: bool
    reason: str
    target_deg: np.ndarray
    measured_deg: np.ndarray
    error_deg: np.ndarray


class PhysicalCommandAdapter:
    """Fail-closed validation boundary for future CB06 control."""

    def __init__(
        self,
        *,
        max_initial_error_deg=2.0,
        max_step_deg=0.5,
        max_age_s=0.25,
    ):
        self.max_initial_error_deg = max_initial_error_deg
        self.max_step_deg = max_step_deg
        self.max_age_s = max_age_s

        self.last_targets = {}
        self.transmission_enabled = False

    @staticmethod
    def angular_error_deg(target, measured):
        return (
            (target - measured + 180.0) % 360.0
        ) - 180.0

    def evaluate(
        self,
        side,
        target_rad,
        measured_rad,
        *,
        received_at,
        clutch_engaged,
        joint_limits_rad,
    ):
        target = np.asarray(target_rad, dtype=float)
        measured = np.asarray(measured_rad, dtype=float)
        limits = np.asarray(joint_limits_rad, dtype=float)

        if side not in ("left", "right"):
            raise ValueError("Invalid follower side")

        if target.shape != (6,) or measured.shape != (6,):
            raise ValueError("Expected six joints")

        if limits.shape != (6, 2):
            raise ValueError("Expected six joint-limit pairs")

        if not all(
            np.isfinite(a).all()
            for a in (target, measured, limits)
        ):
            raise ValueError("Non-finite joint data")

        target_deg = np.rad2deg(target)
        measured_deg = np.rad2deg(measured)

        error = self.angular_error_deg(
            target_deg,
            measured_deg,
        )

        age = time.monotonic() - received_at

        if not np.isfinite(age) or age < 0 or age > self.max_age_s:
            reason = "STALE PHYSICAL STATE"

        elif np.any(target < limits[:, 0]) or np.any(
            target > limits[:, 1]
        ):
            reason = "TARGET OUTSIDE JOINT LIMITS"

        elif np.any(measured < limits[:, 0]) or np.any(
            measured > limits[:, 1]
        ):
            reason = "PHYSICAL STATE OUTSIDE DISPLAY LIMITS"

        elif not clutch_engaged:
            reason = "CLUTCH RELEASED"

        elif side not in self.last_targets:
            if np.max(np.abs(error)) > self.max_initial_error_deg:
                reason = "INITIAL POSE MISMATCH"
            else:
                reason = "INITIAL TARGET VALIDATED"

        else:
            previous = self.last_targets[side]

            step = np.abs(
                self.angular_error_deg(
                    target_deg,
                    previous,
                )
            )

            if np.max(step) > self.max_step_deg:
                reason = "TARGET STEP TOO LARGE"
            else:
                reason = "TARGET VALIDATED"

        accepted = reason in (
            "INITIAL TARGET VALIDATED",
            "TARGET VALIDATED",
        )

        # Preserve accepted targets for continuity checking.
        # This does not transmit them.
        if accepted:
            self.last_targets[side] = target_deg.copy()
        else:
            self.last_targets.pop(side, None)

        return CommandDecision(
            side=side,
            accepted=accepted,
            reason=reason,
            target_deg=target_deg.copy(),
            measured_deg=measured_deg.copy(),
            error_deg=error.copy(),
        )

    def transmit(self, *args, **kwargs):
        raise RuntimeError(
            "PHYSICAL COMMAND TRANSMISSION DISABLED. "
            "No CB06 command backend has been commissioned."
        )
