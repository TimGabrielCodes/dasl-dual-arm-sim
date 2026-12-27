"""Read-only physical follower command preview.

Compares accepted MuJoCo joint targets with measured CB06 joint positions.
This module intentionally contains no physical motion-command interface.
"""

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class FollowerComparison:
    side: str
    target_deg: np.ndarray
    measured_deg: np.ndarray
    error_deg: np.ndarray
    max_error_deg: float
    timestamp: float
    ready: bool
    reason: str


class PhysicalFollowerPreview:
    """Compare simulated follower targets against physical measurements."""

    def __init__(self, *, max_error_deg: float = 5.0):
        self.max_error_deg = float(max_error_deg)
        self.last_result = {}

    def compare(
        self,
        side: str,
        target_rad,
        measured_rad,
        *,
        measurement_timestamp: float,
        max_age_s: float = 0.25,
    ) -> FollowerComparison:
        if side not in ("left", "right"):
            raise ValueError(f"Unknown follower side: {side}")

        target = np.asarray(target_rad, dtype=float)
        measured = np.asarray(measured_rad, dtype=float)

        if target.shape != (6,) or measured.shape != (6,):
            raise ValueError("RB5 follower must have exactly six joints")

        if not np.isfinite(target).all() or not np.isfinite(measured).all():
            raise ValueError("Non-finite joint measurement or target")

        error_deg = np.rad2deg(
            (target - measured + np.pi) % (2 * np.pi) - np.pi
        )

        max_error = float(np.max(np.abs(error_deg)))
        age = time.monotonic() - measurement_timestamp

        if not np.isfinite(age) or age < 0 or age > max_age_s:
            reason = f"Measurement receipt age invalid: {age:.3f}s"
        elif max_error > self.max_error_deg:
            reason = (
                f"Joint target mismatch {max_error:.2f} deg "
                f"exceeds {self.max_error_deg:.2f} deg"
            )
        else:
            reason = "Comparison within configured tolerance"

        result = FollowerComparison(
            side=side,
            target_deg=np.rad2deg(target).copy(),
            measured_deg=np.rad2deg(measured).copy(),
            error_deg=error_deg.copy(),
            max_error_deg=max_error,
            timestamp=time.monotonic(),
            ready=reason == "Comparison within configured tolerance",
            reason=reason,
        )

        self.last_result[side] = result
        return result
