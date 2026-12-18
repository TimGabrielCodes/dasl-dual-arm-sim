"""Cartesian posture symmetry utilities for dual RB5 arms.

The original teleoperation implementation remains unchanged.
All calculations operate on simulated robot geometry.
"""

import mujoco as mj
import numpy as np


JOINTS = (
    "base",
    "shoulder",
    "elbow",
    "wrist1",
    "wrist2",
    "wrist3",
)


def joint_ids(model, side):
    """Return the six RB5 joint identifiers."""

    return np.array([
        model.joint(f"{side}_{name}").id
        for name in JOINTS
    ])


def set_pose(model, data, side, angles):
    """Assign a follower configuration in radians."""

    ids = joint_ids(model, side)

    data.qpos[model.jnt_qposadr[ids]] = angles

    mj.mj_forward(model, data)


def landmarks(model, data, side):
    """Return shoulder, elbow, wrist and endpoint positions."""

    ids = joint_ids(model, side)

    return np.array([
        data.xanchor[ids[1]].copy(),
        data.xanchor[ids[2]].copy(),
        data.xanchor[ids[3]].copy(),
        data.xanchor[ids[4]].copy(),
        data.xanchor[ids[5]].copy(),
        data.site(f"{side}_tip").xpos.copy(),
    ])


def mirror_positions(points):
    """Reflect Cartesian positions across the world YZ plane."""

    mirrored = np.asarray(points, dtype=float).copy()

    mirrored[:, 0] *= -1

    return mirrored


def mirrored_pose(model, data, reference, destination, ready):
    """Find a joint configuration matching the mirrored landmarks."""

    from scipy.optimize import least_squares

    if reference == destination:
        raise ValueError("Reference and destination must differ.")

    target = mirror_positions(
        landmarks(model, data, reference)
    )

    ids = joint_ids(model, destination)

    lower = model.jnt_range[ids, 0]
    upper = model.jnt_range[ids, 1]

    # Use separate simulation data for all optimization trials.
    trial = mj.MjData(model)
    trial.qpos[:] = data.qpos

    def residual(q):
        set_pose(model, trial, destination, q)

        actual = landmarks(model, trial, destination)

        # Give extra importance to elbow and endpoint alignment.
        weights = np.array([
            1.0,
            2.0,
            1.0,
            1.0,
            1.0,
            2.0,
        ])

        geometry_error = (
            (actual - target) * weights[:, None]
        ).flatten()

        # Prefer solutions reasonably close to the original pose
        # when multiple configurations produce similar geometry.
        joint_preference = 0.0001 * (q - ready)

        return np.concatenate([
            geometry_error,
            joint_preference,
        ])

    # Explore different possible mirrored joint configurations.
    starts = [
        ready.copy(),
        -ready.copy(),
        ready * np.array([-1, 1, 1, 1, -1, 1]),
        ready * np.array([1, -1, -1, -1, 1, -1]),
        np.zeros(6),
    ]

    rng = np.random.default_rng(42)

    for _ in range(12):
        starts.append(rng.uniform(lower, upper))

    best = None

    for start in starts:
        result = least_squares(
            residual,
            np.clip(start, lower, upper),
            bounds=(lower, upper),
            max_nfev=400,
        )

        if not np.isfinite(result.cost):
            continue

        if best is None or result.cost < best.cost:
            best = result

    if best is None:
        raise RuntimeError("Unable to calculate mirrored pose.")

    set_pose(model, trial, destination, best.x)

    actual = landmarks(model, trial, destination)

    errors_mm = np.linalg.norm(
        actual - target,
        axis=1,
    ) * 1000

    return {
        "angles": best.x.copy(),
        "errors_mm": errors_mm,
        "maximum_error_mm": float(errors_mm.max()),
        "mean_error_mm": float(errors_mm.mean()),
        "converged": best.success,
    }
