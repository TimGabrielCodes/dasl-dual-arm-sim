"""Fail-closed supervision for the right-arm physical integration.

Three small, independent pieces, all without any transmission:

  RejectionLatch     A rejected proposal blocks that arm until its clutch is
                     released. The block clears only on a released clutch read,
                     never on a later good frame.
  TelemetryWatchdog  Each cycle must produce a fresh telemetry frame within
                     max_age_s. A failed or stale cycle blocks proposals for that
                     cycle. After max_failures in a row the watchdog latches a fault
                     that only an explicit reset() clears (a restart).
  verified_shutdown  Disables the sender, closes every channel it is given, and
                     reports what was done. Errors are recorded, never swallowed.

None of these sends anything. They only decide whether a proposal may be shown
or passed to the gate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


class RejectionLatch:
    """Blocks an arm after a rejected proposal until the clutch is released."""

    def __init__(self):
        self.latched = False
        self.reasons: tuple = ()

    def reject(self, reasons):
        self.latched = True
        self.reasons = tuple(reasons) or ("rejected",)

    def observe_clutch(self, pressed: bool):
        """A released clutch read clears the latch. A pressed read never does."""
        if not pressed:
            self.latched = False
            self.reasons = ()

    def allows_proposal(self) -> bool:
        return not self.latched


class TelemetryWatchdog:
    """Consecutive-failure counter with a latched fault that needs an explicit reset."""

    def __init__(self, max_age_s: float, max_failures: int = 3):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be positive")
        if max_failures < 1:
            raise ValueError("max_failures must be at least 1")
        self.max_age_s = float(max_age_s)
        self.max_failures = int(max_failures)
        self.failures = 0
        self.faulted = False
        self.reason: str | None = None

    def record_ok(self, age_s: float) -> bool:
        """A received frame. Returns True if the frame may be used this cycle."""
        if self.faulted:
            return False
        if not math.isfinite(age_s) or age_s < 0 or age_s > self.max_age_s:
            return self.record_failure(f"stale telemetry ({age_s:.3f} s > {self.max_age_s:.3f} s)")
        self.failures = 0
        return True

    def record_failure(self, reason: str) -> bool:
        """A missing, malformed or stale frame. Always returns False."""
        self.failures += 1
        if self.failures >= self.max_failures and not self.faulted:
            self.faulted = True
            self.reason = f"{self.failures} consecutive telemetry failures; last: {reason}"
        return False

    def reset(self):
        """Explicit restart only. Good frames never clear a latched fault."""
        self.failures = 0
        self.faulted = False
        self.reason = None


@dataclass
class ShutdownReport:
    sender_disabled: bool
    transmitted_count: int
    closed: list = field(default_factory=list)
    close_errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (self.sender_disabled and self.transmitted_count == 0
                and not self.close_errors)


def verified_shutdown(sender, channels=()) -> ShutdownReport:
    """Disable the sender, close each channel, and report what was verified.

    A channel whose close() raises is recorded in close_errors, and the next
    channel is still closed. The sender is disabled before any close, so an
    error cannot leave it enabled.
    """
    sender.enabled = False
    report = ShutdownReport(
        sender_disabled=(sender.enabled is False),
        transmitted_count=sender.transmitted_count,
    )
    for index, channel in enumerate(channels):
        name = getattr(channel, "name", f"channel {index}")
        try:
            channel.close()
            report.closed.append(name)
        except Exception as exc:  # recorded, not swallowed
            report.close_errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return report


# --- physical shutdown (mocked backends only until a backend is commissioned) ----

@dataclass
class SideShutdown:
    side: str
    stop_acknowledged: bool
    idle_verified: bool
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.stop_acknowledged and self.idle_verified


@dataclass
class PhysicalShutdownReport:
    sides: dict
    ok: bool
    note: str = ""


def idle_from_sdata(sdata) -> bool:
    """Idle verification from one telemetry state: idle state, no fault, and tracking
    within the same tolerance the gate uses. Never raises; bad data is 'not idle'."""
    from dasl_rb5_sim.hardware.cb06_health import assess_cb06, controller_fault_reasons

    if sdata is None:
        return False
    try:
        assessment = assess_cb06(sdata, active=False)
        if not assessment.state_ok or controller_fault_reasons(sdata):
            return False
        return bool(assessment.tracking_error_deg <= IDLE_TRACKING_TOL_DEG)
    except Exception:
        return False


IDLE_TRACKING_TOL_DEG = 0.5


def physical_shutdown(sides, *, stop, read_idle, retries=3, idle_timeout_s=2.0, poll_s=0.05,
                      clock=time.monotonic, sleep=time.sleep) -> PhysicalShutdownReport:
    """Stop each side that may have been streaming, then verify it is idle.

    stop(side) -> True when the controller acknowledged the stop.
    read_idle(side) -> True when fresh telemetry shows the arm idle.
    A side is ok only when BOTH the stop is acknowledged AND idle is verified.
    Exceptions are recorded per side; the other sides are still processed.
    KeyboardInterrupt and SystemExit are not caught here: the caller's finally handles them.
    """
    results = {}
    for side in sides:
        entry = SideShutdown(side=side, stop_acknowledged=False, idle_verified=False)
        for _ in range(max(1, retries)):
            try:
                if stop(side) is True:
                    entry.stop_acknowledged = True
                    break
                entry.errors.append("stop not acknowledged")
            except Exception as exc:
                entry.errors.append(f"stop: {type(exc).__name__}: {exc}")
        deadline = clock() + idle_timeout_s
        while not entry.idle_verified and clock() < deadline:
            try:
                if read_idle(side) is True:
                    entry.idle_verified = True
                    break
            except Exception as exc:
                entry.errors.append(f"idle: {type(exc).__name__}: {exc}")
            sleep(poll_s)
        if not entry.idle_verified:
            entry.errors.append("idle not verified before timeout")
        results[side] = entry
    if not results:
        return PhysicalShutdownReport(sides={}, ok=True,
                                      note="no side was streaming; nothing to stop")
    return PhysicalShutdownReport(sides=results, ok=all(e.ok for e in results.values()))
