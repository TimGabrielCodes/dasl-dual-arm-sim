"""Tests for the offline RB5 telemetry adapter."""

import math

import pytest

from dasl_rb5_sim.hardware.telemetry import (
    MockRB5Telemetry,
    RB5TelemetrySource,
)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_mock_telemetry(arm: str) -> None:
    source: RB5TelemetrySource = MockRB5Telemetry(arm)
    sample = source.read()

    assert sample.arm == arm
    assert sample.connected
    assert sample.sequence == 1
    assert len(sample.joint_positions_rad) == 6

    assert all(math.isfinite(value) for value in sample.joint_positions_rad)


def test_sequence_increases() -> None:
    source = MockRB5Telemetry("left")

    first = source.read()
    second = source.read()

    assert second.sequence == first.sequence + 1
    assert second.timestamp >= first.timestamp


def test_disconnected_mock() -> None:
    source = MockRB5Telemetry("right")
    source.connected = False

    with pytest.raises(ConnectionError):
        source.read()


def test_invalid_arm() -> None:
    with pytest.raises(ValueError):
        MockRB5Telemetry("unknown")
