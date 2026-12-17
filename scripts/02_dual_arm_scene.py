"""DASL dual RB5 stationary scene.

MuJoCo version: 4.2.0
Robot model: Rainbow Robotics RB5-850E

Purpose:
    Load two RB5 robots into a shared MuJoCo scene
    and display them without trajectory playback.

This script serves as the baseline for subsequent
dual-arm simulation experiments.
"""

import time

import mujoco as mj
import mujoco.viewer

from rb5_model import MODEL_PATH


def main():
    """Create and display two stationary RB5 robots."""

    # --------------------------------------------------
    # 1. Create the parent MuJoCo scene.
    # --------------------------------------------------
    scene = mj.MjSpec()
    scene.modelname = "DASL Dual RB5"

    # --------------------------------------------------
    # 2. Load two independent RB5 model specifications.
    #
    # Both models come from Rainbow Robotics' official
    # MJCF file. No robot geometry is recreated.
    # --------------------------------------------------
    left = mj.MjSpec.from_file(str(MODEL_PATH))
    right = mj.MjSpec.from_file(str(MODEL_PATH))

    # --------------------------------------------------
    # 3. Define mounting locations.
    #
    # Left robot:  Y = -0.6 m
    # Right robot: Y = +0.6 m
    #
    # Total separation: 1.2 m
    # --------------------------------------------------
    left_mount = scene.worldbody.add_frame(
        pos=[0, -0.6, 0],
    )

    right_mount = scene.worldbody.add_frame(
        pos=[0, 0.6, 0],
    )

    # --------------------------------------------------
    # 4. Attach both robots to the scene.
    #
    # Verified MuJoCo 4.2.0 API:
    # MjSpec.attach(child, prefix, suffix, site, frame)
    #
    # Prefixes prevent duplicate joint/body names.
    # --------------------------------------------------
    scene.attach(
        left,
        prefix="left_",
        suffix="",
        frame=left_mount,
    )

    scene.attach(
        right,
        prefix="right_",
        suffix="",
        frame=right_mount,
    )

    # --------------------------------------------------
    # 5. Compile the scene.
    #
    # Each RB5 has six joints.
    # Two robots should produce twelve joints.
    # --------------------------------------------------
    model = scene.compile()
    data = mj.MjData(model)

    if model.njnt != 12 or model.nq != 12:
        raise RuntimeError("Expected two six-joint RB5 robots.")

    # --------------------------------------------------
    # 6. Configure visualization.
    #
    # Color the robots differently to distinguish them.
    # --------------------------------------------------
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = model.body(body_id).name

        if body_name.startswith("left_"):
            model.geom_rgba[geom_id, :3] = [0.20, 0.72, 0.82]

        elif body_name.startswith("right_"):
            model.geom_rgba[geom_id, :3] = [0.95, 0.65, 0.25]

    # Increase scene illumination.
    model.vis.headlight.ambient[:] = 0.65
    model.vis.headlight.diffuse[:] = 0.85

    # --------------------------------------------------
    # 7. Initialize the robot joint positions.
    #
    # qpos0 contains the model's default configuration.
    # mj_forward updates body and geometry positions.
    # --------------------------------------------------
    data.qpos[:] = model.qpos0
    mj.mj_forward(model, data)

    # --------------------------------------------------
    # 8. Print simulation information.
    # --------------------------------------------------
    print("\n===== DASL DUAL RB5 SCENE =====")
    print(f"MuJoCo version: {mj.__version__}")
    print(f"Robots: 2")
    print(f"Joints: {model.njnt}")
    print(f"Position coordinates: {model.nq}")
    print(f"Bodies: {model.nbody}")
    print(f"Geometries: {model.ngeom}")
    print("Opening stationary dual-arm scene...")
    print("===============================\n")

    # --------------------------------------------------
    # 9. Launch the MuJoCo viewer.
    #
    # No joint updates are performed.
    # Both robots remain stationary.
    # --------------------------------------------------
    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        # Position the camera to show both robots.
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.45]
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20

        # Keep the viewer responsive until closed.
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
