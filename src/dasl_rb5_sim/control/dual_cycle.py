"""Shared planning steps for the dual-arm Cartesian teleoperation.

Used by examples/dual_cb06_cartesian_async.py (physical) and by the
simulation validation harness, so both run identical planning and
prediction. Nothing here transmits commands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dasl_rb5_sim._teleop.mapping import Limits, plan_step


def apply_operating_profile(
    settings,
    *,
    speed_mm_s,
    accel_mm_s2,
    joint_speed_deg_s,
    lead_mm,
):
    """Apply an approved operating profile on top of the upstream settings.

    Values may only lower the upstream caps. Raises ValueError otherwise.
    Returns the Limits object used by plan_step.
    """
    values = np.array([speed_mm_s, accel_mm_s2, joint_speed_deg_s, lead_mm])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid approved operating profile")

    if speed_mm_s > min(settings.mapping.speed_mm_s, settings.mapping.speed_tangential_mm_s):
        raise ValueError("Speed exceeds upstream configured cap")

    if accel_mm_s2 > settings.mapping.accel_mm_s2:
        raise ValueError("Acceleration exceeds upstream configured cap")

    period = settings.servo.period_s

    settings.mapping.speed_mm_s = speed_mm_s
    settings.mapping.speed_tangential_mm_s = speed_mm_s
    settings.mapping.accel_mm_s2 = accel_mm_s2

    settings.mapping.lead_per_step = min(
        settings.mapping.lead_per_step,
        lead_mm / (speed_mm_s * period),
    )

    settings.safety.joint_speed_deg_per_cycle = np.minimum(
        settings.safety.joint_speed_deg_per_cycle,
        joint_speed_deg_s * period,
    ).tolist()

    return Limits(settings)


@dataclass(frozen=True)
class Candidate:
    target: np.ndarray | None
    dq: np.ndarray | None
    reason: str | None
    plan: object | None


class CycleKinematics:
    """Per-call view of one arm's kinematic model that reuses the Jacobian.

    One instance lives for one plan_candidate call (one arm, one control cycle), so the cache
    cannot outlive its cycle or cross arms. The key is the exact bytes of the joint vector and
    the finite-difference step: a hit returns the same matrix the model would compute, so
    planning results are bitwise identical. Every other attribute is forwarded to the model.
    """

    def __init__(self, model):
        self._model = model
        self._key = None
        self._jac = None
        self.hits = 0
        self.misses = 0

    def __getattr__(self, name):
        return getattr(self._model, name)

    def jacobian(self, q, h_deg=1e-4):
        key = (np.asarray(q, dtype=float).tobytes(), float(h_deg))
        if key == self._key:
            self.hits += 1
            return self._jac.copy()
        self.misses += 1
        jac = self._model.jacobian(q, h_deg)
        self._key, self._jac = key, jac.copy()
        return jac

    def predict(self, q, dp_mm, jac=None, dyaw_deg=0.0):
        # Same expression as RB5Model.predict, with the Jacobian served from the cache.
        if jac is None:
            jac = self.jacobian(q)
        return np.degrees(np.linalg.solve(jac, np.r_[dp_mm, 0, 0, np.radians(dyaw_deg)]))


def plan_candidate(
    previous_target,
    goal,
    measured,
    q_deg,
    model,
    workspace,
    limits,
    watch,
    previous_step,
    lead_mm,
):
    """One planning step: Taeuk's plan_step, then the joint prediction.

    previous_target, goal, measured: mm (controller frame).
    q_deg: measured joints, degrees.
    Returns a Candidate. When reason is not None, nothing may be sent.
    """
    model = CycleKinematics(model)  # plan_step and predict share one Jacobian for this q
    plan = plan_step(
        previous_target,
        goal,
        measured,
        q_deg,
        model,
        workspace,
        {"target": 0.0, "desired": 0.0, "tcp": 0.0, "base_az0": None},
        limits,
        watch,
        previous_step,
    )

    if plan.stop:
        return Candidate(None, None, str(plan.stop), plan)

    requested = np.asarray(plan.target, dtype=float)
    if not np.isfinite(requested).all() or np.linalg.norm(requested - measured) > lead_mm + 1e-8:
        return Candidate(None, None, "Approved Cartesian lead exceeded", plan)

    dq = model.predict(q_deg, requested - measured, dyaw_deg=0.0)
    if not np.isfinite(dq).all():
        return Candidate(None, None, "non-finite joint increment", plan)

    if np.any(np.abs(dq) > limits.max_dq_deg + 1e-9):
        return Candidate(None, None, "Approved joint lead exceeded", plan)

    return Candidate(requested, np.asarray(dq, dtype=float), None, plan)


def held_target_increment(model, q_deg, target_mm, tcp_mm):
    """Joint increment (deg) from the measured pose toward a frozen target, and the reasons it cannot be used.

    Used only for a late hold. The increment is derived from the measured TCP, not taken as zero:
    a zero increment against the previous command is not zero movement of the measured follower.
    """
    try:
        dq = CycleKinematics(model).predict(
            np.asarray(q_deg, float),
            np.asarray(target_mm, float) - np.asarray(tcp_mm, float),
        )
    except np.linalg.LinAlgError:
        return np.zeros(6), ["frozen target: singular Jacobian at measured pose"]
    return dq, []


def held_target_envelope_reasons(info, target_mm, workspace):
    """Reasons a held target must be refused, from a fresh envelope check and the workspace."""
    reasons = []
    if info["measured_stop"]:
        reasons.append(f"measured pose: {info['measured_stop']}")
    if info["predicted_stop"]:
        reasons.append(f"frozen target path: {info['predicted_stop']}")
    if info["clearance"] is not None:
        reasons.append(f"frozen target clearance: {info['clearance']}")
    target = np.asarray(target_mm, float)
    if np.linalg.norm(workspace.clamp(target) - target) > 1e-9:
        reasons.append("frozen target outside workspace")
    return reasons

