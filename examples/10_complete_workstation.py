"""DASL-RB5-Sim complete workstation preview.

Displays both RB-Y1 leaders beside the shoulder-mounted
RB5 followers using deterministic mirrored initialization.
"""

from dasl_rb5_sim.core.run import run_cli

from importlib import import_module
import time

import mujoco as mj
import numpy as np

from dasl_rb5_sim.scenes.side_by_side import SideBySide
from dasl_rb5_sim.robots.poses import mirrored_ready_pose

from dasl_rb5_sim.robots.symmetry import (
    landmarks,
    mirror_positions,
    set_pose,
)

from dasl_rb5_sim.visualization.viewer import SimulationViewer


scene = import_module("27_aligned")
virtual = import_module("21_virtual_leader")


def main():

    # All workstation dimensions are expressed in meters.
    rig = SideBySide(
        shoulder_height=1.50,
        shoulder_width=0.20,
        leader_height=1.20,
        leader_x=-1.65,
        leader_y=0.0,
    )

    model, chains, pairs = scene.make_scene(rig=rig)
    data = mj.MjData(model)

    # Reuse the original teleoperation configuration.
    settings, _ = virtual.load_settings(
        virtual.REPO / "configs/sim.yaml"
    )

    ready = np.deg2rad(
        np.asarray(
            settings.ready_pose.joints_deg,
            dtype=float,
        )
    )

    # Deterministic initialization without numerical optimization.
    followers = mirrored_ready_pose(ready)

    leaders = np.deg2rad([
        [0, 35, 0, -45, 0, 0, 0],
        [0, -35, 0, -45, 0, 0, 0],
    ])

    for k, side in enumerate(scene.SIDES):

        ids = [
            model.joint(name).id
            for name in chains[side]
        ]

        data.qpos[model.jnt_qposadr[ids]] = leaders[k]

        set_pose(
            model,
            data,
            side,
            followers[k],
        )

    mj.mj_forward(model, data)

    print("\n===== DASL RB5 WORKSTATION =====")
    print("Virtual RB-Y1 leaders: 2")
    print("RB5 followers: 2")
    print("Total joints:", model.njnt)
    print("Leader height:", rig.leader_height * 1000, "mm")
    print("Follower height:", rig.shoulder_height * 1000, "mm")
    print("Numerical optimization: NONE")
    print("Hardware commands: NONE")

    print("\n===== FOLLOWER JOINTS (DEG) =====")
    print(np.rad2deg(followers).round(3))

    # Verify the actual leader station position.
    np.testing.assert_allclose(
        data.body("leader").xpos,
        [rig.leader_x, rig.leader_y, rig.leader_height],
        atol=1e-8,
        rtol=0,
    )

    print("\nLeader station placement: PASS")

    # Verify deterministic Cartesian symmetry.
    left = landmarks(model, data, "left")
    right = landmarks(model, data, "right")

    expected = mirror_positions(left)

    errors = np.linalg.norm(
        right - expected,
        axis=1,
    ) * 1000

    print("\n===== CARTESIAN SYMMETRY =====")

    names = [
        "Shoulder",
        "Elbow",
        "Wrist 1",
        "Wrist 2",
        "Wrist 3",
        "Endpoint",
    ]

    for name, error in zip(names, errors):
        print(f"{name:14s} {error:.6f} mm")

    print(f"Maximum error: {errors.max():.6f} mm")

    # Experimental positional symmetry tolerance.
    if np.isfinite(errors).all() and errors.max() < 0.01:
        print("Deterministic positional symmetry: PASS")
    else:
        print("Deterministic positional symmetry: REVIEW")

    # Verify all model joint limits.
    q = data.qpos[model.jnt_qposadr]

    outside = (
        (q < model.jnt_range[:, 0])
        | (q > model.jnt_range[:, 1])
    ) & model.jnt_limited.astype(bool)

    if np.isfinite(q).all() and not np.any(outside):
        print("Joint limits: PASS")
    else:
        print("Joint limits: FAIL")

    # Reuse the existing RB5 inter-arm clearance checks.
    distances = np.array([
        mj.mj_geomDistance(
            model,
            data,
            a,
            b,
            10.0,
            None,
        )
        for a, b in pairs
    ]) * 1000

    print(
        f"Minimum monitored clearance: "
        f"{distances.min():.3f} mm"
    )

    if np.isfinite(distances).all() and distances.min() >= 50:
        print("Monitored inter-arm clearance: PASS")
    else:
        print("Monitored inter-arm clearance: FAIL")

    print("Workstation collision validation: pending")

    # Center the camera between the two stations.
    center_x = rig.leader_x / 2

    def default_camera(cam):
        cam.lookat[:] = [center_x, 0, 0.90]
        cam.distance = 4.10
        cam.azimuth = 90
        cam.elevation = -14

    def overhead_camera(cam):
        cam.lookat[:] = [center_x, 0, 0.75]
        cam.distance = 4.10
        cam.azimuth = 90
        cam.elevation = -89

    print("\n===== VIEWER CONTROLS =====")
    print("V: Toggle overhead camera")
    print("Close viewer to exit.")
    print("Static workstation preview only.")

    with SimulationViewer(
        model,
        data,
        camera_callback=default_camera,
        top_camera_callback=overhead_camera,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:

        while viewer.is_running():
            viewer.sync()
            time.sleep(.02)

    print("Workstation preview closed successfully.")


if __name__ == "__main__":
    run_cli(main)
