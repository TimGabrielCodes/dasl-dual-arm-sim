"""Dual-arm supervisory interlock, independent of hardware command APIs.

This module never transmits commands. A latched fault disables both sides until
explicit reset with both clutches released and fresh, healthy telemetry.
"""
from dataclasses import dataclass
import math
import time

SIDES = ("left", "right")

@dataclass(frozen=True)
class ArmStatus:
    telemetry_at: float
    clutch_pressed: bool
    controller_ok: bool
    leader_ok: bool
    clearance_ok: bool

class DualArmInterlock:
    def __init__(self, max_age_s=0.25):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be positive")
        self.max_age_s = max_age_s
        self.fault = "NOT COMMISSIONED"
        self.armed = False
        self._release_seen = {side: False for side in SIDES}

    def _validate(self, states, now):
        if set(states) != set(SIDES):
            return "BOTH ARMS REQUIRED"
        for side in SIDES:
            s = states[side]
            if not math.isfinite(s.telemetry_at) or not 0 <= now - s.telemetry_at <= self.max_age_s:
                return f"{side.upper()} TELEMETRY STALE"
            if not s.controller_ok:
                return f"{side.upper()} CONTROLLER FAULT"
            if not s.leader_ok:
                return f"{side.upper()} LEADER FAULT"
            if not s.clearance_ok:
                return f"{side.upper()} CLEARANCE FAULT"
        return None

    def reset(self, states, *, now=None):
        now = time.monotonic() if now is None else now
        issue = self._validate(states, now)
        if issue:
            self.trip(issue)
            return False, issue
        if any(states[s].clutch_pressed for s in SIDES):
            return False, "RELEASE BOTH CLUTCHES TO RESET"
        self.fault = None
        self.armed = True
        self._release_seen = {side: True for side in SIDES}
        return True, "ARMED - NO PHYSICAL TRANSMISSION"

    def trip(self, reason):
        self.fault = str(reason)
        self.armed = False
        self._release_seen = {side: False for side in SIDES}

    def evaluate(self, states, *, now=None):
        now = time.monotonic() if now is None else now
        issue = self._validate(states, now)
        if issue:
            self.trip(issue)
        if not self.armed:
            return {side: False for side in SIDES}, self.fault
        allowed = {}
        for side in SIDES:
            pressed = states[side].clutch_pressed
            if not pressed:
                self._release_seen[side] = True
            allowed[side] = bool(pressed and self._release_seen[side])
        return allowed, "INTERLOCK HEALTHY - ADVISORY ONLY"
