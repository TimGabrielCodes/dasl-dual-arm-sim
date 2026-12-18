"""Preview the DASL workstation and candidate resting posture."""

from dasl_rb5_sim.core.run import run_cli

from importlib import import_module
import time

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from dasl_rb5_sim.scenes.workstation import Workstation
from dasl_rb5_sim.visualization.viewer import SimulationViewer


scene = import_module("27_aligned")
virtual = import_module("21_virtual_leader")


def fit_pose(model, data, rig, side, ready):
    """Fit a candidate posture to human-inspired Cartesian targets."""

    sign = 1 if side == "left" else -1

    names = [
        "base",
        "shoulder",
        "elbow",
        "wrist1",
        "wrist2",
        "wrist3",
    ]

    ids = [
        model.joint(f"{side}_{name}").id
        for name in names
    ]

    addresses = model.jnt_qposadr[ids]

    lower = model.jnt_range[ids, 0] + np.deg2rad(1)
    upper = model.jnt_range[ids, 1] - np.deg2rad(1)

    shoulder_id = ids[1]
    elbow_id = ids[2]

    # Target the upper arm slightly outward and downward.
    angle = np.deg2rad(15)

    upper_direction = np.array([
        sign * np.sin(angle),
        0.0,
        -np.cos(angle),
    ])

    # Bring both tool endpoints toward a shared workspace.
    hand_target = np.array([
        sign * .15,
        -.35,
        rig.shoulder_height - .25,
    ])

    def residual(q):
        data.qpos[addresses] = q
        mj.mj_forward(model, data)

        shoulder = data.xanchor[shoulder_id]
        elbow = data.xanchor[elbow_id]
        hand = data.site(f"{side}_tip").xpos

        upper_arm = elbow - shoulder
        length = np.linalg.norm(upper_arm)

        direction = upper_arm / max(length, 1e-9)

        return np.concatenate([
            3.0 * (hand - hand_target),
            .45 * (direction - upper_direction),
            .015 * (q - ready),
        ])

    # Multiple deterministic starting points reduce
    # dependence on a single inverse-kinematics solution.
    rng = np.random.default_rng(42)

    starts = [np.clip(ready, lower, upper)]

    for _ in range(8):
        starts.append(rng.uniform(lower, upper))

    results = [
        least_squares(
            residual,
            start,
            bounds=(lower, upper),
            max_nfev=250,
        )
        for start in starts
    ]

    best = min(results, key=lambda result: result.cost)

    data.qpos[addresses] = best.x
    mj.mj_forward(model, data)

    hand = data.site(f"{side}_tip").xpos.copy()
    error = np.linalg.norm(hand - hand_target) * 1000

    print(f"\n===== {side.upper()} FOLLOWER =====")
    print("Candidate joints (deg):")
    print(np.rad2deg(best.x).round(2))
    print("Endpoint (mm):", (hand * 1000).round(2))
    print(f"Target error: {error:.2f} mm")
    print("Optimizer converged:", best.success)

    return best.x.copy()


def main():
    rig = Workstation(
        shoulder_width=.20,
        left_pitch=90,
        right_pitch=-90,
    )

    model, chains, pairs = scene.make_scene(rig=rig)
    data = mj.MjData(model)

    settings, _ = virtual.load_settings(
        virtual.REPO / "configs/sim.yaml"
    )

    ready = np.deg2rad(
        np.asarray(settings.ready_pose.joints_deg, dtype=float)
    )

    # Preserve the existing virtual leader home configuration.
    homes = [
        [0, 35, 0, -45, 0, 0, 0],
        [0, -35, 0, -45, 0, 0, 0],
    ]

    for side, home in zip(scene.SIDES, homes):
        ids = [model.joint(name).id for name in chains[side]]
        data.qpos[model.jnt_qposadr[ids]] = np.deg2rad(home)

    mj.mj_forward(model, data)

    print("\n===== DASL WORKSTATION PREVIEW =====")
    print("Hardware commands: NONE")
    print("Mode: Static geometry and pose inspection")
    print(f"Shoulder height: {rig.shoulder_height * 1000:.0f} mm")
    print(f"Mounting separation: {rig.shoulder_width * 1000:.0f} mm")
    print("Original ready pose:", np.rad2deg(ready).round(3))

    for side in scene.SIDES:
        fit_pose(model, data, rig, side, ready)

    mj.mj_forward(model, data)

    # Evaluate the existing monitored RB5 geometry pairs.
    distances = np.array([
        mj.mj_geomDistance(model, data, a, b, 10.0, None)
        for a, b in pairs
    ]) * 1000

    print(f"\nMinimum monitored clearance: {distances.min():.2f} mm")

    if not np.isfinite(distances).all() or distances.min() < 50:
        print("WARNING: Candidate fails monitored clearance.")

    print("Workstation collision validation: pending")
    print("Static preview only.")
    print("Press V to switch cameras.")

    def default_camera(cam):
        cam.lookat[:] = [0, 0, .95]
        cam.distance = 3.4
        cam.azimuth = 90
        cam.elevation = -15

    def overhead_camera(cam):
        cam.lookat[:] = [0, .20, .75]
        cam.distance = 3.6
        cam.azimuth = 90
        cam.elevation = -89

    with SimulationViewer(
        model,
        data,
        camera_callback=default_camera,
        top_camera_callback=overhead_camera,
    ) as viewer:

        while viewer.is_running():
            viewer.sync()
            time.sleep(.02)


if __name__ == "__main__":
    run_cli(main)
