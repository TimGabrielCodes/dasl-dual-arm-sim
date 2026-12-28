"""Transmit-disabled CB06 joint-servo backend.

This module NEVER opens a hardware command connection and NEVER calls
rbpodo.Cobot.move_servo_j().

It validates target continuity and records simulated servo commands.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from dasl_rb5_sim.hardware.physical_command_adapter import (
    PhysicalCommandAdapter,
)


@dataclass(frozen=True)
class ServoCommand:
    side: str
    joint_deg: np.ndarray
    created_at: float
    sequence: int
    method: str = "move_servo_j"


class DryRunServoSink:
    """In-memory destination. No network or physical robot access."""

    def __init__(self):
        self.commands: list[ServoCommand] = []

    def submit(self, command: ServoCommand) -> None:
        self.commands.append(command)

    def clear(self) -> None:
        self.commands.clear()


class CB06ServoBackend:
    """Validate joint targets and prepare dry-run CB06 commands."""

    def __init__(
        self,
        *,
        max_initial_error_deg: float = 2.0,
        max_step_deg: float = 0.5,
        max_age_s: float = 0.25,
        min_period_s: float = 0.02,
        sink: DryRunServoSink | None = None,
    ):
        self.validator = PhysicalCommandAdapter(
            max_initial_error_deg=max_initial_error_deg,
            max_step_deg=max_step_deg,
            max_age_s=max_age_s,
        )

        self.sink = sink if sink is not None else DryRunServoSink()
        self.min_period_s = min_period_s

        self.last_submission: dict[str, float] = {}
        self.sequence: dict[str, int] = {
            "left": 0,
            "right": 0,
        }

        self.enabled = False
        self.reason = "TRANSMISSION DISABLED"

    def submit(
        self,
        side: str,
        target_rad: np.ndarray,
        measured_rad: np.ndarray,
        *,
        received_at: float,
        clutch_engaged: bool,
        joint_limits_rad: np.ndarray,
    ) -> tuple[bool, str]:

        now = time.monotonic()

        # Rate-limit BEFORE validation. The validator records accepted targets;
        # rate-limited targets must not advance that continuity state.
        last = self.last_submission.get(side)
        if last is not None and now - last < self.min_period_s:
            return False, "RATE LIMITED"

        # Validate only targets that can be submitted to the dry-run sink.
        decision = self.validator.evaluate(
            side,
            target_rad,
            measured_rad,
            received_at=received_at,
            clutch_engaged=clutch_engaged,
            joint_limits_rad=joint_limits_rad,
        )

        if not decision.accepted:
            self.last_submission.pop(side, None)
            return False, decision.reason

        self.sequence[side] += 1

        command = ServoCommand(
            side=side,
            joint_deg=decision.target_deg.copy(),
            created_at=now,
            sequence=self.sequence[side],
        )

        # This sink is strictly in-memory.
        self.sink.submit(command)

        self.last_submission[side] = now

        return True, "DRY RUN COMMAND PREPARED"

    def stop(self, side: str | None = None) -> None:
        """Reset dry-run continuity state; no hardware stop is issued."""

        if side is None:
            self.validator.last_targets.clear()
            self.last_submission.clear()
        else:
            self.validator.last_targets.pop(side, None)
            self.last_submission.pop(side, None)

    def transmit(self, *args, **kwargs):
        raise RuntimeError(
            "CB06 HARDWARE TRANSMISSION IS DISABLED"
        )
