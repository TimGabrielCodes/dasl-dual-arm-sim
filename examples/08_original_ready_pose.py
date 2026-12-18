"""Preview the original RB5 teleoperation ready pose."""

from dasl_rb5_sim.core.run import run_cli

from importlib import import_module
import time

import mujoco as mj
import numpy as np

from dasl_rb5_sim.scenes.workstation import Workstation
from dasl_rb5_sim.visualization.viewer import SimulationViewer

scene = import_module("27_aligned")
virtual = import_module("21_virtual_leader")


def main():
    # Reuse the existing workstation configuration.
    rig = Workstation()

    model, chains, pairs = scene.make_scene(rig=rig)
    data = mj.MjData(model)

    # Load the original teleoperation configuration.
    config = virtual.REPO / "configs/sim.yaml"

    settings, _ = virtual.load_settings(config)

    ready_deg = np.asarray(
        settings.ready_pose.joints_deg,
        dtype=float,
    )

    assert ready_deg.shape == (6,)
    assert np.isfinite(ready_deg).all()

    ready_rad = np.deg2rad(ready_deg)

    joints = (
        "base",
        "shoulder",
        "elbow",
        "wrist1",
        "wrist2",
        "wrist3",
    )

    # Preserve the virtual leader home positions.
    homes = [
        [0, 35, 0, -45, 0, 0, 0],
        [0, -35, 0, -45, 0, 0, 0],
    ]

    for side, home in zip(scene.SIDES, homes):
        leader_ids = [
            model.joint(name).id
            for name in chains[side]
        ]

        data.qpos[model.jnt_qposadr[leader_ids]] = (
            np.deg2rad(home)
        )

        # Apply the original ready pose without optimization.
        follower_ids = [
            model.joint(f"{side}_{name}").id
            for name in joints
        ]

        data.qpos[model.jnt_qposadr[follower_ids]] = ready_rad

    mj.mj_forward(model, data)

    print("\n===== ORIGINAL RB5 READY POSE =====")
    print("Configuration:", config)
    print("Shoulder height:", rig.shoulder_height * 1000, "mm")
    print("Mounting separation:", rig.shoulder_width * 1000, "mm")
    print("Pose optimization: DISABLED")
    print("Hardware commands: NONE")

    for name, angle in zip(joints, ready_deg):
        print(f"{name:12s} {angle:10.3f} deg")

    # Report endpoint positions in world coordinates.
    print("\n===== ENDPOINT POSITIONS =====")

    for side in scene.SIDES:
        endpoint = data.site(f"{side}_tip").xpos * 1000

        print(f"{side.capitalize()}: {endpoint.round(3)} mm")

    # Check model joint limits.
    q = data.qpos[model.jnt_qposadr]

    outside = (
        (q < model.jnt_range[:, 0])
        | (q > model.jnt_range[:, 1])
    ) & model.jnt_limited.astype(bool)

    print("\n===== VALIDATION =====")

    if np.any(outside):
        for joint_id in np.flatnonzero(outside):
            print("Joint limit exceeded:", model.joint(joint_id).name)
    else:
        print("Joint limits: PASS")

    # Evaluate the existing monitored inter-arm pairs.
    distances = np.array([
        mj.mj_geomDistance(
            model, data, a, b, 10.0, None
        )
        for a, b in pairs
    ]) * 1000

    print(f"Minimum monitored clearance: {distances.min():.3f} mm")

    if not np.isfinite(distances).all() or distances.min() < 50:
        print("WARNING: Monitored clearance violation.")

    print("Workstation collision checks: pending")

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

    print("\nPress V to switch cameras.")
    print("Close the viewer to exit.")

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
