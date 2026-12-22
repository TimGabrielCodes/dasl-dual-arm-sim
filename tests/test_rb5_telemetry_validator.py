"""Offline fault-injection tests for RB5 telemetry."""

from dataclasses import replace
import math

from dasl_rb5_sim.hardware.telemetry import (
    MockRB5Telemetry,
)
from dasl_rb5_sim.hardware.telemetry_validator import (
    RB5TelemetryValidator,
)


LIMIT = math.radians(179.91)
LIMITS = tuple((-LIMIT, LIMIT) for _ in range(6))


def make_validator():
    return RB5TelemetryValidator(
        joint_limits_rad=LIMITS,
        max_age_s=0.25,
    )


def test_valid_sample():
    sample = MockRB5Telemetry("left").read()
    result = make_validator().validate(sample, now=sample.timestamp)
    assert result.valid


def test_stale_sample():
    sample = MockRB5Telemetry("left").read()
    result = make_validator().validate(sample, now=sample.timestamp + 0.5)
    assert not result.valid
    assert "Stale telemetry" in result.errors


def test_repeated_sequence():
    sample = MockRB5Telemetry("left").read()
    validator = make_validator()

    assert validator.validate(sample, now=sample.timestamp).valid

    result = validator.validate(sample, now=sample.timestamp)
    assert not result.valid


def test_nonfinite_joint():
    sample = MockRB5Telemetry("right").read()
    invalid = replace(
        sample,
        joint_positions_rad=(
            math.nan,
            *sample.joint_positions_rad[1:],
        ),
    )

    result = make_validator().validate(invalid, now=invalid.timestamp)
    assert not result.valid


def test_joint_limit_violation():
    sample = MockRB5Telemetry("left").read()
    invalid = replace(
        sample,
        joint_positions_rad=(
            math.radians(185),
            *sample.joint_positions_rad[1:],
        ),
    )

    result = make_validator().validate(invalid, now=invalid.timestamp)
    assert not result.valid


def test_independent_arms():
    validator = make_validator()
    left = MockRB5Telemetry("left").read()
    right = MockRB5Telemetry("right").read()

    assert validator.validate(left, now=left.timestamp).valid

    assert validator.validate(right, now=right.timestamp).valid
