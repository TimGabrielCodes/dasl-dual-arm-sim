"""Validate RB5 telemetry without connecting to physical hardware."""

from dataclasses import dataclass
import math

from .telemetry import RB5Telemetry


@dataclass(frozen=True)
class TelemetryValidation:
    valid: bool
    errors: tuple[str, ...]


class RB5TelemetryValidator:
    """Validate samples independently for each robot arm."""

    def __init__(
        self,
        *,
        joint_limits_rad: tuple[tuple[float, float], ...],
        max_age_s: float = 0.25,
    ) -> None:
        if len(joint_limits_rad) != 6:
            raise ValueError("Expected six joint-limit pairs.")

        if max_age_s <= 0:
            raise ValueError("max_age_s must be positive.")

        for lower, upper in joint_limits_rad:
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError("Invalid joint limits.")

        self.joint_limits_rad = joint_limits_rad
        self.max_age_s = max_age_s
        self._last_sequence: dict[str, int] = {}

    def validate(
        self,
        sample: RB5Telemetry,
        *,
        now: float,
    ) -> TelemetryValidation:
        errors: list[str] = []

        if sample.arm not in {"left", "right"}:
            errors.append("Unknown arm")

        if not sample.connected:
            errors.append("Disconnected")

        if not math.isfinite(sample.timestamp):
            errors.append("Invalid timestamp")
        else:
            age = now - sample.timestamp

            if age > self.max_age_s:
                errors.append("Stale telemetry")
            elif age < -0.01:
                errors.append("Timestamp is in the future")

        previous = self._last_sequence.get(sample.arm)

        if previous is not None and sample.sequence <= previous:
            errors.append("Repeated or out-of-order sequence")

        if len(sample.joint_positions_rad) != 6:
            errors.append("Expected six joints")
        else:
            for index, (position, limits) in enumerate(
                zip(sample.joint_positions_rad, self.joint_limits_rad),
                start=1,
            ):
                lower, upper = limits

                if not math.isfinite(position):
                    errors.append(f"J{index}: non-finite position")
                elif not lower <= position <= upper:
                    errors.append(f"J{index}: outside joint limits")

        if not errors:
            self._last_sequence[sample.arm] = sample.sequence

        return TelemetryValidation(
            valid=not errors,
            errors=tuple(errors),
        )
