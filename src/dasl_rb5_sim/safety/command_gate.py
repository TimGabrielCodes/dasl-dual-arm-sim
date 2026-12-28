"""Fail-closed gate for every follower command.

The gate receives already-computed check results and returns an
approval only when every check passed. Any missing, non-finite or
failed input rejects the command. Nothing here transmits anything.

Only an Approval issued by CommandGate.evaluate() is accepted by
hardware.transmit.ServoSender.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDES = ("left", "right")

# Module-private token. Approvals carry it; ServoSender checks it.
_ISSUER = object()


@dataclass(frozen=True)
class GateInputs:
    """All facts the gate needs for one follower command.

    Angles are degrees; positions are millimetres.
    Reason fields are None when that check passed, otherwise a short text.
    """

    side: str
    target_mm: np.ndarray
    dq_deg: np.ndarray
    max_dq_deg: np.ndarray
    telemetry_age_s: float
    max_age_s: float
    tracking_error_deg: float
    tracking_tol_deg: float
    controller_faults: tuple = ()
    interlock_allowed: bool = False
    interlock_reason: str | None = None
    measured_stop: str | None = None
    predicted_stop: str | None = None
    envelope_reason: str | None = None
    clearance_reason: str | None = None
    leader_reason: str | None = None
    late_gap_s: float | None = None
    max_gap_s: float = 0.03


@dataclass(frozen=True)
class Approval:
    """Proof that CommandGate accepted one command. Not constructible elsewhere."""

    side: str
    target_mm: tuple
    dq_deg: tuple
    _issuer: object = None

    @property
    def valid(self) -> bool:
        return self._issuer is _ISSUER


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    reasons: tuple
    approval: Approval | None


class CommandGate:
    """Evaluate GateInputs. Default is reject."""

    def evaluate(self, g: GateInputs) -> GateDecision:
        reasons: list[str] = []

        if g.side not in SIDES:
            reasons.append(f"unknown side {g.side!r}")

        target = np.asarray(g.target_mm, dtype=float)
        dq = np.asarray(g.dq_deg, dtype=float)
        limit = np.asarray(g.max_dq_deg, dtype=float)

        if target.shape != (3,) or not np.isfinite(target).all():
            reasons.append("target not finite 3-vector")
        if dq.shape != (6,) or not np.isfinite(dq).all():
            reasons.append("joint increment not finite 6-vector")
        if limit.shape != (6,) or not np.isfinite(limit).all():
            reasons.append("joint speed limit invalid")

        age = g.telemetry_age_s
        if not np.isfinite(age) or age < 0 or age > g.max_age_s:
            reasons.append(f"stale telemetry ({age:.3f} s > {g.max_age_s:.3f} s)")

        if not np.isfinite(g.tracking_error_deg):
            reasons.append("tracking error not finite")
        elif g.tracking_error_deg > g.tracking_tol_deg:
            reasons.append(
                f"tracking error {g.tracking_error_deg:.2f} deg > {g.tracking_tol_deg:.2f} deg"
            )

        reasons.extend(f"controller: {f}" for f in g.controller_faults)

        if not g.interlock_allowed:
            reasons.append(f"interlock: {g.interlock_reason or 'not allowed'}")

        for label, value in (
            ("measured state", g.measured_stop),
            ("predicted state", g.predicted_stop),
            ("envelope", g.envelope_reason),
            ("clearance", g.clearance_reason),
            ("leader", g.leader_reason),
        ):
            if value:
                reasons.append(f"{label}: {value}")

        if np.isfinite(dq).all() and np.isfinite(limit).all() and np.any(np.abs(dq) > limit + 1e-9):
            reasons.append("joint speed limit exceeded")

        if g.late_gap_s is not None and g.late_gap_s > g.max_gap_s:
            reasons.append(f"late: {g.late_gap_s * 1000:.1f} ms since last send")

        if reasons:
            return GateDecision(False, tuple(reasons), None)

        approval = Approval(
            side=g.side,
            target_mm=tuple(float(v) for v in target),
            dq_deg=tuple(float(v) for v in dq),
            _issuer=_ISSUER,
        )
        return GateDecision(True, (), approval)
