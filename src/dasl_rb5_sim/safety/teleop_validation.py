"""Validate simulated RB5 teleoperation candidates.

This module reuses the collision monitors owned by Simulation.
It never sends physical robot commands.
"""

import mujoco as mj
import numpy as np


def validate_teleop_step(
    sim,
    trial,
    addresses,
    side,
    proposed_dq,
    joint_ids,
    *,
    max_step_deg=1.0,
):
    """Return (accepted_q, reason).

    accepted_q is None when the proposed movement is rejected.
    The live simulation and the caller's accepted state are not mutated.
    """
    if side not in addresses:
        raise ValueError(f"Unknown follower side: {side}")

    model = sim.model
    addr = addresses[side]
    current = np.asarray(sim.data.qpos[addr], dtype=float).copy()
    dq = np.asarray(proposed_dq, dtype=float)

    if dq.shape != current.shape or not np.isfinite(dq).all():
        return None, "Invalid joint movement"

    target = current + dq
    limits = model.jnt_range[joint_ids[side]]
    lo, hi = limits.T

    if (
        not np.isfinite(target).all()
        or np.any(target < lo)
        or np.any(target > hi)
    ):
        return None, "predicted joint outside display limits"

    if not sim.pairs:
        raise RuntimeError("Inter-arm collision pairs are missing")

    start_q = sim.data.qpos.copy()
    target_q = start_q.copy()
    target_q[addr] = target

    count = max(
        1,
        int(np.ceil(
            np.max(np.abs(np.degrees(dq))) / max_step_deg
        )),
    )

    for fraction in np.linspace(0.0, 1.0, count + 1):
        trial.qpos[:] = start_q + fraction * (target_q - start_q)
        mj.mj_forward(model, trial)

        distances = np.asarray([
            mj.mj_geomDistance(model, trial, a, b, 10.0, None)
            for a, b in sim.pairs
        ])

        if not np.isfinite(distances).all():
            return None, "Invalid inter-arm clearance"

        clearance = float(distances.min())
        if clearance < 0.050:
            return None, (
                f"Inter-arm clearance {clearance * 1000:.2f} mm "
                "below 50 mm"
            )

        if sim.workstation_monitor is not None:
            reason = sim.workstation_monitor.violation(trial)
            if reason is not None:
                return None, reason

        reason = sim.arm_monitor.violation(trial)
        if reason is not None:
            return None, reason

    trial.qpos[:] = target_q
    mj.mj_forward(model, trial)

    return target.copy(), None
