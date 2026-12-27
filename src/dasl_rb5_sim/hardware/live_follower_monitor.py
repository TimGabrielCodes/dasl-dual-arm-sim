"""Live read-only monitoring of physical RB5 followers.

Each CB06 controller is polled by one dedicated worker.
Joint measurements are normalized into MuJoCo joint coordinates.

IMPORTANT:
    No physical motion commands are implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np

from dasl_rb5_sim.hardware.physical_follower import (
    PhysicalFollowerPreview,
)
from dasl_rb5_sim.hardware.physical_telemetry_viewer import (
    display_pose,
)


@dataclass(frozen=True)
class JointSnapshot:
    joints_rad: np.ndarray
    received_at: float
    sequence: int


class TelemetryWorker:
    """Read one CB06 controller without blocking MuJoCo."""

    def __init__(
        self,
        telemetry,
        joint_limits,
        *,
        period_s=0.05,
    ):
        self.telemetry = telemetry
        self.joint_limits = np.asarray(
            joint_limits, dtype=float
        ).copy()
        self.period_s = float(period_s)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

        self._snapshot = None
        self._error = None
        self._sequence = 0

    def start(self):
        if self._thread is not None:
            return

        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="cb06-shadow-telemetry",
        )
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            started = time.monotonic()

            try:
                sample = self.telemetry.read()

                if sample is None:
                    raise RuntimeError(
                        "CB06 returned no telemetry"
                    )

                # Use the same coordinate conversion as
                # the working ready-pose capture.
                pose = display_pose(
                    sample,
                    self.joint_limits,
                )

                q = np.asarray(
                    pose.joint_positions_rad,
                    dtype=float,
                ).copy()

                if q.shape != (6,):
                    raise ValueError(
                        "Expected six RB5 joints"
                    )

                if not np.isfinite(q).all():
                    raise ValueError(
                        "Non-finite CB06 joint position"
                    )

                with self._lock:
                    self._sequence += 1

                    self._snapshot = JointSnapshot(
                        joints_rad=q,
                        received_at=time.monotonic(),
                        sequence=self._sequence,
                    )

                    self._error = None

            except Exception as exc:
                with self._lock:
                    self._error = (
                        f"{type(exc).__name__}: {exc}"
                    )

            elapsed = time.monotonic() - started

            self._stop.wait(
                max(0.0, self.period_s - elapsed)
            )

    def latest(self):
        with self._lock:
            return self._snapshot, self._error

    def stop(self):
        self._stop.set()

        if self._thread is not None:
            self._thread.join(timeout=2.0)


class LiveFollowerMonitor:
    """Compare accepted simulated targets with live CB06 poses."""

    def __init__(
        self,
        telemetry_by_side,
        joint_limits_by_side,
        *,
        max_error_deg=5.0,
        poll_period_s=0.05,
    ):
        self.workers = {
            side: TelemetryWorker(
                adapter,
                joint_limits_by_side[side],
                period_s=poll_period_s,
            )
            for side, adapter in telemetry_by_side.items()
        }

        self.preview = PhysicalFollowerPreview(
            max_error_deg=max_error_deg
        )

    def start(self):
        for worker in self.workers.values():
            worker.start()

    def compare(
        self,
        side,
        target_rad,
        *,
        max_age_s=0.25,
    ):
        snapshot, error = self.workers[side].latest()

        if error is not None:
            return None, f"TELEMETRY ERROR: {error}"

        if snapshot is None:
            return None, "WAITING FOR TELEMETRY"

        age = time.monotonic() - snapshot.received_at

        if age < 0 or age > max_age_s:
            return None, (
                f"STALE TELEMETRY: {age:.3f}s"
            )

        result = self.preview.compare(
            side,
            target_rad,
            snapshot.joints_rad,
            measurement_timestamp=snapshot.received_at,
            max_age_s=max_age_s,
        )

        return result, result.reason

    def stop(self):
        for worker in self.workers.values():
            worker.stop()
