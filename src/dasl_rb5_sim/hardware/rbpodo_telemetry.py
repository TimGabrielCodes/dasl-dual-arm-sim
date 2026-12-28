"""Read-only RB5 telemetry adapter for visualization.

Uses local monotonic reception timestamps.
Monitors the controller clock independently.

Does not issue physical robot commands.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .telemetry import RB5Telemetry


class RBPodoTelemetry:
    """Read measured RB5 joint positions through CobotData."""

    def __init__(self, channel, arm="left"):
        if arm not in {"left", "right"}:
            raise ValueError("Invalid arm")

        self.channel = channel
        self.arm = arm

        # Local packet sequence.
        self.sequence = 0

        # Communication diagnostics.
        self.last_latency_ms = 0.0
        self.last_received = None

        # Controller clock diagnostics.
        self.controller_time = None
        self.controller_clock_advancing = False
        self.repeated_timestamps = 0

    def read(self) -> RB5Telemetry:
        """Receive and validate one telemetry packet."""

        start = time.monotonic()

        packet = self.channel.request_data(0.05)

        received = time.monotonic()

        self.last_latency_ms = (received - start) * 1000.0

        # ----------------------------------------------------
        # COMMUNICATION VALIDATION
        # ----------------------------------------------------

        if packet is None:
            raise TimeoutError("CB06 telemetry request timed out")

        if self.last_latency_ms > 50.0:
            raise TimeoutError(f"Slow CB06 response: {self.last_latency_ms:.2f} ms")

        state = packet.sdata

        # ----------------------------------------------------
        # CONTROLLER STATUS
        # ----------------------------------------------------

        initialization = int(state.init_state_info) & 0x3F

        if initialization != 6:
            raise ValueError(f"Arm initialization incomplete: {initialization}")

        mode = int(state.real_vs_simulation_mode) & 0x0F

        # Telemetry is read-only in either controller mode.
        # Never change the controller mode from this adapter.
        if mode not in (0, 1):
            raise ValueError(f"Unknown CB06 controller mode: {mode}")
        self.controller_mode = "simulation" if mode == 1 else "real"

        # ----------------------------------------------------
        # CONTROLLER CLOCK DIAGNOSTICS
        # ----------------------------------------------------

        stamp = float(state.time)

        if (
            self.controller_time is not None
            and math.isfinite(stamp)
            and stamp > self.controller_time
        ):
            self.controller_clock_advancing = True
            self.repeated_timestamps = 0

        else:
            self.controller_clock_advancing = False
            self.repeated_timestamps += 1

        self.controller_time = stamp

        # ----------------------------------------------------
        # MEASURED ENCODER POSITIONS
        # ----------------------------------------------------

        measured_deg = np.asarray(
            state.jnt_ang,
            dtype=float,
        ).copy()

        if measured_deg.shape != (6,):
            raise ValueError("Expected six measured joint positions")

        if not np.isfinite(measured_deg).all():
            raise ValueError("Non-finite encoder measurements")

        # Preserve original measurements in degrees.
        self.measured_deg = measured_deg.copy()

        # Internal telemetry convention uses radians.
        measured_rad = np.deg2rad(measured_deg)

        # Local receipt time tracks communication freshness.
        # It cannot prove encoder measurements are fresh.
        self.sequence += 1
        self.last_received = received

        return RB5Telemetry(
            arm=self.arm,
            timestamp=received,
            joint_positions_rad=tuple(measured_rad),
            connected=True,
            sequence=self.sequence,
        )
