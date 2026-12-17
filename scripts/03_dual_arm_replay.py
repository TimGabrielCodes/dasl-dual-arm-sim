"""DASL dual RB5 trajectory replay.

MuJoCo: 4.2.0
Models: Official Rainbow Robotics RB5-850E
Trajectory: Taeuk's validated teleoperation output

Features:
- Two independently mounted RB5 robots
- 12 independently addressable joints
- Opposite-phase trajectory playback
- Improved robot colors and lighting
- Closer camera view
"""

import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

from rb5_model import MODEL_PATH


ROOT = Path(__file__).resolve().parents[1]

TRAJECTORY_PATH = ROOT / "outputs" / "rb5_trajectory.npy"

JOINT_NAMES = (
    "base",
    "shoulder",
    "elbow",
    "wrist1",
    "wrist2",
    "wrist3",
)


def create_scene():
    """Create two RB5 robots in one MuJoCo scene."""

    scene = mj.MjSpec()
    scene.modelname = "DASL Dual RB5"

    left = mj.MjSpec.from_file(str(MODEL_PATH))
    right = mj.MjSpec.from_file(str(MODEL_PATH))

    left_mount = scene.worldbody.add_frame(
        pos=[0, -0.6, 0],
    )

    right_mount = scene.worldbody.add_frame(
        pos=[0, 0.6, 0],
    )

    # MuJoCo 4.2.0 MjSpec attachment API.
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

    model = scene.compile()
    data = mj.MjData(model)

    if model.njnt != 12 or model.nq != 12:
        raise RuntimeError("Expected two 6-joint RB5 robots.")

    return model, data


def get_joint_indices(model, prefix):
    """Return position indices for one RB5 robot."""

    indices = []

    for name in JOINT_NAMES:
        joint_name = prefix + name

        joint_id = mj.mj_name2id(
            model,
            mj.mjtObj.mjOBJ_JOINT,
            joint_name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Missing joint: {joint_name}")

        indices.append(int(model.jnt_qposadr[joint_id]))

    return np.array(indices, dtype=int)


def configure_visuals(model):
    """Improve robot visibility."""

    # Light blue-gray robot appearance.
    model.geom_rgba[:, :3] = [0.75, 0.82, 0.90]

    # Distinguish the left and right robots.
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = model.body(body_id).name

        if body_name.startswith("left_"):
            model.geom_rgba[geom_id, :3] = [0.20, 0.72, 0.82]

        elif body_name.startswith("right_"):
            model.geom_rgba[geom_id, :3] = [0.95, 0.65, 0.25]

    # Brighter scene illumination.
    model.vis.headlight.ambient[:] = 0.65
    model.vis.headlight.diffuse[:] = 0.85


def load_trajectory():
    """Load the validated RB5 joint trajectory."""

    if not TRAJECTORY_PATH.is_file():
        raise FileNotFoundError(f"Trajectory not found: {TRAJECTORY_PATH}")

    trajectory = np.load(
        TRAJECTORY_PATH,
        allow_pickle=False,
    )

    if trajectory.ndim != 2 or trajectory.shape[1] != 6:
        raise ValueError(f"Expected trajectory shape (N, 6), got {trajectory.shape}")

    if len(trajectory) == 0:
        raise ValueError("Trajectory is empty.")

    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectory contains invalid values.")

    return trajectory


def main():
    model, data = create_scene()

    configure_visuals(model)

    trajectory = load_trajectory()

    left_ids = get_joint_indices(model, "left_")

    right_ids = get_joint_indices(model, "right_")

    # Replay the original motion and its reverse.
    playback = np.vstack(
        (
            trajectory,
            trajectory[::-1],
        )
    )

    data.qpos[:] = model.qpos0

    # Initialize both arms in valid trajectory poses.
    data.qpos[left_ids] = np.radians(playback[0])

    data.qpos[right_ids] = np.radians(playback[-1])

    mj.mj_forward(model, data)

    print("\n===== DASL DUAL RB5 REPLAY =====")
    print(f"MuJoCo: {mj.__version__}")
    print(f"Robots: 2")
    print(f"Joints: {model.njnt}")
    print(f"Trajectory frames: {len(trajectory)}")
    print(f"Playback frames: {len(playback)}")
    print(f"Left joint indices: {left_ids}")
    print(f"Right joint indices: {right_ids}")
    print("Opening MuJoCo viewer...")
    print("Maximize the window for a full-screen view.")
    print("================================\n")

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False,
        show_right_ui=True,
    ) as viewer:
        # Improved camera positioning.
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.45]
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20

        frame = 0
        frame_period = 0.02

        while viewer.is_running():
            start = time.perf_counter()

            left_angles = playback[frame]
            right_angles = playback[len(playback) - 1 - frame]

            with viewer.lock():
                data.qpos[left_ids] = np.radians(left_angles)

                data.qpos[right_ids] = np.radians(right_angles)

                mj.mj_forward(model, data)

            viewer.sync()

            frame = (frame + 1) % len(playback)

            elapsed = time.perf_counter() - start
            time.sleep(max(0.0, frame_period - elapsed))


if __name__ == "__main__":
    main()
