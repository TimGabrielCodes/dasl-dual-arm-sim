'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from copy import copy, deepcopy
from types import SimpleNamespace
import numpy as np


PLANNING_RESERVE_MM = 10.0


def bounded_expanded_candidate(
    previous_target, goal, reference, q, model,
    workspace, limits, watch, previous_step,
    lead_mm, lower, upper
):
    from dasl_rb5_sim._teleop.mapping import clip_step
    from dasl_rb5_sim.control.dual_cycle import (
        Candidate, CycleKinematics, plan_candidate
    )

    previous = np.asarray(previous_target, float)
    reference = np.asarray(reference, float)
    prev_step = np.asarray(previous_step, float)

    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)

    base = np.asarray(
        workspace.world_offset(previous), float
    )

    R = np.column_stack([
        workspace.world_offset(previous + e) - base
        for e in np.eye(3)
    ])

    if not np.allclose(
        R.T @ R, np.eye(3), rtol=0., atol=1e-8
    ):
        raise ValueError("Invalid workspace transformation")

    if np.any(base < lower-1e-6) or np.any(base > upper+1e-6):
        return Candidate(
            None, None,
            "Previous target outside hard workspace",
            None
        )

    # Reserve space inside the hard boundary without
    # commanding an unexpected inward jump.
    lo = np.minimum(lower + PLANNING_RESERVE_MM, base)
    hi = np.maximum(upper - PLANNING_RESERVE_MM, base)

    world_goal = workspace.world_offset(goal)

    limited_goal = (
        previous
        + R.T @ (np.clip(world_goal, lo, hi) - base)
    )

    cached = CycleKinematics(model)

    c = plan_candidate(
        previous, limited_goal, reference, q,
        cached, workspace, limits, watch,
        prev_step, lead_mm
    )

    if c.reason not in (
        None, "Approved joint lead exceeded"
    ):
        return c

    requested = np.asarray(c.plan.target, float)
    requested_world = workspace.world_offset(requested)

    step = requested - previous
    step_world = R @ step

    # Conservative discrete target braking.
    a = float(limits.max_dstep_mm) / np.sqrt(3.)
    brake_t = 1.

    if a > 0.:
        for i, v in enumerate(step_world):
            if abs(v) < 1e-12:
                continue

            distance = max(
                0.,
                hi[i]-base[i] if v > 0
                else base[i]-lo[i]
            )

            cap = (
                2.*distance /
                (1.+np.sqrt(1.+2.*distance/a))
            )

            brake_t = min(brake_t, cap/abs(v))

    # Preserve ordinary upstream targets when valid.
    if (
        c.reason is None
        and brake_t >= 1.
        and np.all(requested_world >= lo-1e-7)
        and np.all(requested_world <= hi+1e-7)
    ):
        return c

    dq0 = cached.predict(
        q, previous-reference, dyaw_deg=0.
    )

    dq1 = cached.predict(
        q, requested-reference, dyaw_deg=0.
    )

    caps = np.asarray(limits.max_dq_deg, float)

    if not all(
        np.isfinite(v).all()
        for v in (requested, step, dq0, dq1, caps)
    ):
        return Candidate(
            None, None, "non-finite guarded target", c.plan
        )

    # Find the valid portion of the proposed segment.
    first, last = 0., brake_t

    constraints = list(zip(base, step_world, lo, hi))

    constraints += list(zip(
        dq0, dq1-dq0, -caps, caps
    ))

    for start, delta, low, high in constraints:

        if abs(delta) < 1e-12:

            if not low-1e-10 <= start <= high+1e-10:
                return Candidate(
                    None, None,
                    "No bounded target on planned segment",
                    c.plan
                )

            continue

        x, y = sorted((
            (low-start)/delta,
            (high-start)/delta
        ))

        first = max(first, x)
        last = min(last, y)

    if first > last or last < 0.:
        return Candidate(
            None, None,
            "No bounded target on planned segment",
            c.plan
        )

    t = float(np.clip(last, 0., 1.))

    target = previous + t*step
    next_step = target - previous

    dq = cached.predict(
        q, target-reference, dyaw_deg=0.
    )

    step_dq = cached.predict(
        q, next_step, dyaw_deg=0.
    )

    if (
        not np.isfinite(dq).all()
        or not np.isfinite(step_dq).all()
    ):
        return Candidate(
            None, None, "non-finite guarded target", c.plan
        )

    if (
        np.any(np.abs(dq) > caps+1e-9)
        or np.any(np.abs(step_dq) > caps+1e-9)
        or np.linalg.norm(target-reference) > lead_mm+1e-8
        or np.linalg.norm(workspace.clamp(target)-target) > 1e-6
        or np.any(workspace.world_offset(target) < lo-1e-7)
        or np.any(workspace.world_offset(target) > hi+1e-7)
    ):
        return Candidate(
            None, None,
            "Guarded target failed final checks",
            c.plan
        )

    if (
        limits.max_dstep_mm > 0.
        and np.linalg.norm(next_step-prev_step)
            > limits.max_dstep_mm+1e-8
    ):
        return Candidate(
            None, None,
            "Guarded target would exceed acceleration cap",
            c.plan
        )

    scale, _ = watch.speed_scale(
        np.asarray(q)+dq, cached
    )

    limited_step = clip_step(
        next_step, previous,
        limits.max_step_mm*scale,
        limits.max_tangential_step_mm*scale
    )

    if np.linalg.norm(limited_step-next_step) > 1e-6:
        return Candidate(
            None, None,
            "Guarded target would exceed speed cap",
            c.plan
        )

    stop = watch.stop_reason(
        watch.margins(np.asarray(q)+dq, cached)
    )

    if stop:
        return Candidate(None, None, str(stop), c.plan)

    plan = SimpleNamespace(**vars(c.plan))
    plan.target = target.copy()
    plan.max_dq = float(np.max(np.abs(dq)))

    plan.flags = {
        **plan.flags,
        "direct_guard": True
    }

    return Candidate(target, dq, None, plan)


def cycle_fk_model(model):
    """Cache only exact upstream flange transforms for one arm and cycle.

    Watch.shoulder_margin(), tcp() and jacobian() all use flange().
    Reuse the upstream calculation without changing any of those methods.
    Never cache telemetry, limit decisions or collision decisions.
    """
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    if type(model) is not RB5Model:
        return model
    cached = copy(model)
    flange = cached.flange
    dh = cached._dh
    transforms = {}
    matrices = {}

    def cached_dh(theta, d, a, alpha):
        # Upstream flange() supplies fixed Python numeric constants for d,
        # a and alpha. Preserve the scalar dtype and exact bits of theta.
        angle = np.asarray(theta)
        key = (angle.dtype.str, angle.tobytes(), d, a, alpha)
        if key not in matrices:
            matrices[key] = dh(theta, d, a, alpha).copy()
        return matrices[key].copy()

    cached._dh = cached_dh

    def cached_flange(q):
        a = np.asarray(q)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in transforms:
            transforms[key] = flange(q).copy()
        return transforms[key].copy()

    cached.flange = cached_flange
    return cached
