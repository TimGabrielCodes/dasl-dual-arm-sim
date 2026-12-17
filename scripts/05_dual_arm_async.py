"""Independent RB5 dual-arm trajectory replay.

MuJoCo: 4.2.0

Reuses the validated scene, joint indexing, visual configuration,
and trajectory loading from Script 03.

Both robots have independent trajectory inputs. This is kinematic
replay, not closed-loop motor control or physical teleoperation.
"""

import importlib.util
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_03 = Path(__file__).with_name("03_dual_arm_replay.py")

# Load Script 03 without copying its validated implementation.
spec = importlib.util.spec_from_file_location("dual_arm_replay", SCRIPT_03)

if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load {SCRIPT_03}")

replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def build_independent_trajectories(source):
    """Build two independently timed trajectories from validated poses.

    Left robot:
        Lift -> Return -> Hold.

    Right robot:
        Hold -> Lift -> Return.

    Both trajectories reuse the same validated RB5 joint configurations.
    """

    # One complete lift-and-return cycle.
    cycle = np.concatenate((source, source[::-1]), axis=0)

    # Hold duration in frames.
    hold_frames = len(source)

    # Left moves first, then waits.
    left = np.concatenate(
        (
            cycle,
            np.repeat(cycle[-1:], hold_frames, axis=0),
        ),
        axis=0,
    )

    # Right waits first, then moves.
    right = np.concatenate(
        (
            np.repeat(cycle[:1], hold_frames, axis=0),
            cycle,
        ),
        axis=0,
    )

    return left, right


def validate_trajectory(model, trajectory, prefix):
    """Verify every commanded angle against the model's joint limits."""

    if trajectory.ndim != 2 or trajectory.shape[1] != 6:
        raise ValueError(f"{prefix}: expected (N, 6) trajectory.")

    if not np.isfinite(trajectory).all():
        raise ValueError(f"{prefix}: trajectory contains nonfinite values.")

    for column, joint_name in enumerate(replay.JOINT_NAMES):
        name = f"{prefix}{joint_name}"
        joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)

        if joint_id < 0:
            raise RuntimeError(f"Missing joint: {name}")

        if model.jnt_limited[joint_id]:
            lower, upper = model.jnt_range[joint_id]
            angles = np.radians(trajectory[:, column])

            if np.any(angles < lower - 1e-8) or np.any(angles > upper + 1e-8):
                raise ValueError(f"{name}: joint limit exceeded.")


def main():
    """Replay two independent joint trajectories in one scene."""

    model, data = replay.create_scene()
    replay.configure_visuals(model)

    source = replay.load_trajectory()

    left_trajectory, right_trajectory = build_independent_trajectories(source)

    validate_trajectory(model, left_trajectory, "left_")
    validate_trajectory(model, right_trajectory, "right_")

    left_ids = replay.get_joint_indices(model, "left_")
    right_ids = replay.get_joint_indices(model, "right_")

    data.qpos[:] = model.qpos0
    data.qpos[left_ids] = np.radians(left_trajectory[0])
    data.qpos[right_ids] = np.radians(right_trajectory[0])

    mj.mj_forward(model, data)

    print("\n===== DASL INDEPENDENT DUAL RB5 =====")
    print(f"MuJoCo: {mj.__version__}")
    print(f"Robots: 2")
    print(f"Joints: {model.njnt}")
    print(f"Left trajectory frames: {len(left_trajectory)}")
    print(f"Right trajectory frames: {len(right_trajectory)}")
    print("Left arm: lift, return, hold")
    print("Right arm: hold, lift, return")
    print("Joint limits: PASSED")
    print("====================================\n")

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.45]
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20

        frame = 0
        frame_period = 0.02

        while viewer.is_running():
            start = time.perf_counter()

            # Each robot reads its own trajectory.
            left_angles = left_trajectory[frame]
            right_angles = right_trajectory[frame]

            with viewer.lock():
                data.qpos[left_ids] = np.radians(left_angles)
                data.qpos[right_ids] = np.radians(right_angles)

                mj.mj_forward(model, data)

            viewer.sync()

            frame = (frame + 1) % len(left_trajectory)

            elapsed = time.perf_counter() - start
            time.sleep(max(0.0, frame_period - elapsed))


if __name__ == "__main__":
    main()
