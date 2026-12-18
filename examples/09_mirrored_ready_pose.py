"""DASL-RB5-Sim mirrored ready pose experiment."""

from dasl_rb5_sim.core.run import run_cli

from importlib import import_module
import time

import mujoco as mj
import numpy as np

from dasl_rb5_sim.scenes.workstation import Workstation

from dasl_rb5_sim.robots.symmetry import (
    JOINTS,
    joint_ids,
    landmarks,
    mirrored_pose,
    set_pose,
)

from dasl_rb5_sim.visualization.viewer import SimulationViewer


scene = import_module("27_aligned")
virtual = import_module("21_virtual_leader")


def main():
    rig = Workstation()

    model, chains, pairs = scene.make_scene(rig=rig)

    data = mj.MjData(model)

    # Load Taeuk's original ready pose.
    settings, _ = virtual.load_settings(
        virtual.REPO / "configs/sim.yaml"
    )

    ready = np.deg2rad(
        np.asarray(
            settings.ready_pose.joints_deg,
            dtype=float,
        )
    )

    assert ready.shape == (6,)
    assert np.isfinite(ready).all()

    # Preserve the virtual leader home positions.
    homes = [
        [0, 35, 0, -45, 0, 0, 0],
        [0, -35, 0, -45, 0, 0, 0],
    ]

    for side, home in zip(scene.SIDES, homes):
        ids = [
            model.joint(name).id
            for name in chains[side]
        ]

        data.qpos[model.jnt_qposadr[ids]] = (
            np.deg2rad(home)
        )

        set_pose(model, data, side, ready)

    mj.mj_forward(model, data)

    # Select the arm with the lower elbow as our reference.
    elbow_heights = {
        side: landmarks(model, data, side)[1, 2]
        for side in scene.SIDES
    }

    reference = min(
        elbow_heights,
        key=elbow_heights.get,
    )

    destination = (
        "right" if reference == "left" else "left"
    )

    print("\n===== DASL RB5 MIRRORED POSE =====")
    print("Reference arm:", reference)
    print("Mirrored arm:", destination)
    print("Hardware commands: NONE")

    print("\nOriginal ready pose (degrees):")
    print(np.rad2deg(ready).round(3))

    # Calculate a complementary follower posture.
    result = mirrored_pose(
        model,
        data,
        reference,
        destination,
        ready,
    )

    set_pose(
        model,
        data,
        destination,
        result["angles"],
    )

    # Report both joint configurations.
    print("\n===== JOINT COMPARISON =====")
    print(f"{'Joint':14s} {'Left':>12s} {'Right':>12s}")

    left = np.rad2deg(
        data.qpos[
            model.jnt_qposadr[joint_ids(model, "left")]
        ]
    )

    right = np.rad2deg(
        data.qpos[
            model.jnt_qposadr[joint_ids(model, "right")]
        ]
    )

    for name, lq, rq in zip(JOINTS, left, right):
        print(f"{name:14s} {lq:12.3f} {rq:12.3f}")

    print("\n===== CARTESIAN SYMMETRY ERROR =====")

    names = [
        "Shoulder",
        "Elbow",
        "Wrist 1",
        "Wrist 2",
        "Wrist 3",
        "Endpoint",
    ]

    for name, error in zip(names, result["errors_mm"]):
        print(f"{name:14s} {error:10.4f} mm")

    print(
        f"\nMean error: "
        f"{result['mean_error_mm']:.4f} mm"
    )

    print(
        f"Maximum error: "
        f"{result['maximum_error_mm']:.4f} mm"
    )

    print("Optimizer converged:", result["converged"])

    # Confirm that the original reference pose was retained.
    reference_ids = joint_ids(model, reference)

    np.testing.assert_allclose(
        data.qpos[model.jnt_qposadr[reference_ids]],
        ready,
        atol=1e-10,
        rtol=0,
    )

    print("Original reference pose preserved: PASS")

    # Check all limited joints.
    q = data.qpos[model.jnt_qposadr]

    outside = (
        (q < model.jnt_range[:, 0])
        | (q > model.jnt_range[:, 1])
    ) & model.jnt_limited.astype(bool)

    print("\n===== CONFIGURATION VALIDATION =====")

    if not np.isfinite(q).all() or np.any(outside):
        print("Joint limits: FAIL")
    else:
        print("Joint limits: PASS")

    # Check the existing monitored RB5 geometry pairs.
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

    if not np.isfinite(distances).all() or distances.min() < 50:
        print("Inter-arm clearance: FAIL")
    else:
        print("Inter-arm clearance: PASS")

    print("Workstation collision validation: pending")

    # Display actual follower endpoint positions.
    print("\n===== ENDPOINT POSITIONS (MM) =====")

    for side in scene.SIDES:
        endpoint = data.site(
            f"{side}_tip"
        ).xpos * 1000

        print(f"{side.capitalize()}: {endpoint.round(3)}")

    def default_camera(cam):
        cam.lookat[:] = [0, 0, 1.0]
        cam.distance = 3.4
        cam.azimuth = 90
        cam.elevation = -15

    def overhead_camera(cam):
        cam.lookat[:] = [0, .20, .75]
        cam.distance = 3.6
        cam.azimuth = 90
        cam.elevation = -89

    print("\n===== VIEWER CONTROLS =====")
    print("V: Toggle camera")
    print("Close viewer to exit.")
    print("Static pose inspection only.")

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
