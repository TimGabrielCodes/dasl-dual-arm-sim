"""Offline RB5 telemetry interface and deterministic mock implementation."""

from dataclasses import dataclass
from typing import Protocol
import math
import time

import numpy as np


JOINT_COUNT = 6


@dataclass(frozen=True)
class RB5Telemetry:
    """A single telemetry sample for one RB5-850 arm."""

    arm: str
    timestamp: float
    joint_positions_rad: tuple[float, ...]
    connected: bool
    sequence: int


class RB5TelemetrySource(Protocol):
    """Common interface for mock and future RBPodo telemetry."""

    def read(self) -> RB5Telemetry:
        """Return the latest telemetry sample."""
        ...


class MockRB5Telemetry:
    """Generate repeatable, synthetic joint telemetry without hardware."""

    def __init__(
        self,
        arm: str,
        *,
        amplitude_rad: float = 0.2,
        frequency_hz: float = 0.1,
    ) -> None:
        if arm not in {"left", "right"}:
            raise ValueError("Arm must be 'left' or 'right'.")

        self.arm = arm
        self.amplitude_rad = amplitude_rad
        self.frequency_hz = frequency_hz
        self.sequence = 0
        self.start_time = time.monotonic()
        self.connected = True

    def read(self) -> RB5Telemetry:
        now = time.monotonic()

        if not self.connected:
            raise ConnectionError(f"Mock {self.arm} RB5 is disconnected.")

        elapsed = now - self.start_time
        phase = 0.0 if self.arm == "left" else math.pi

        positions = tuple(
            self.amplitude_rad
            * math.sin(
                2.0 * math.pi * self.frequency_hz * elapsed + phase + joint * 0.2
            )
            for joint in range(JOINT_COUNT)
        )

        self.sequence += 1

        return RB5Telemetry(
            arm=self.arm,
            timestamp=now,
            joint_positions_rad=positions,
            connected=True,
            sequence=self.sequence,
        )
