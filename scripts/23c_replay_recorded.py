"""DASL Script 23C — Replay Taeuk's recorded demonstration.

Uses the original recorded encoder angles from Episode 65.

Features:
    - Offline MuJoCo kinematic replay
    - Original recorded joint angles
    - Taeuk's configured joint-limit validation
    - Explicit reporting of MJCF limit discrepancies
    - Full MuJoCo viewer panels
    - No hardware commands

The original MJCF and recorded trajectory remain unchanged.
"""

import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np
import yaml

from rb5_model import load_rb5


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TAEUK_REPO = ROOT.parent / "rb5-lunchbox-packing"

CONFIG = TAEUK_REPO / "configs" / "sim.yaml"

EPISODE = ROOT / "outputs" / "taeuk_episode_065.npz"

JOINT_NAMES = (
    "base",
    "shoulder",
    "elbow",
    "wrist1",
    "wrist2",
    "wrist3",
)

# Playback speed multiplier.
# 1.0 = original recording speed.
# 0.5 = half speed.
# 2.0 = double speed.
PLAYBACK_SPEED = 1.0


# ============================================================
# 2. Load the original demonstration
# ============================================================

def load_recording():

    if not EPISODE.is_file():
        raise FileNotFoundError(EPISODE)

    with np.load(EPISODE, allow_pickle=False) as recording:

        trajectory = recording["joints_deg"].copy()

        gripper = recording["gripper"].copy()

        fps = float(recording["fps"].item())

    if trajectory.shape != (1714, 6):
        raise ValueError(
            f"Unexpected trajectory shape: {trajectory.shape}"
        )

    if not np.isfinite(trajectory).all():
        raise ValueError("Invalid joint values.")

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid recording frequency.")

    if gripper.shape != (len(trajectory),):
        raise ValueError("Unexpected gripper data shape.")

    if not np.isfinite(gripper).all():
        raise ValueError("Invalid gripper values.")

    return trajectory, gripper, fps


# ============================================================
# 3. Read Taeuk's configured joint limits
# ============================================================

def load_configured_limits():

    if not CONFIG.is_file():
        raise FileNotFoundError(CONFIG)

    with CONFIG.open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    limits = np.asarray(
        settings["safety"]["joint_limit_deg"],
        dtype=float,
    )

    if (
        limits.shape != (6,)
        or not np.isfinite(limits).all()
        or np.any(limits <= 0)
    ):
        raise ValueError("Invalid configured joint limits.")

    return limits


# ============================================================
# 4. Validate the recorded trajectory
# ============================================================

def validate_trajectory(model, trajectory, limits):

    indices = []

    print("\n===== JOINT VALIDATION =====")

    for column, name in enumerate(JOINT_NAMES):

        joint_id = mj.mj_name2id(
            model,
            mj.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Missing joint: {name}")

        indices.append(
            int(model.jnt_qposadr[joint_id])
        )

        angles = trajectory[:, column]

        # Original MuJoCo model limits, in degrees.
        lower, upper = np.degrees(
            model.jnt_range[joint_id]
        )

        # Taeuk's configured symmetric joint limits.
        configured_limit = limits[column]

        if np.any(np.abs(angles) > configured_limit):

            raise ValueError(
                f"{name} exceeds Taeuk's configured limits."
            )

        print(
            f"{name:<10} "
            f"min={angles.min():9.3f}° "
            f"max={angles.max():9.3f}° "
            f"configured=±{configured_limit:.1f}° "
            f"PASS"
        )

        # Check the original MJCF limits separately.
        if model.jnt_limited[joint_id]:

            bad = np.flatnonzero(
                (angles < lower) | (angles > upper)
            )

            if len(bad):

                # Only permit the specific discrepancy
                # previously measured in Episode 65.
                expected_frames = np.arange(152, 371)

                known_discrepancy = (
                    name == "wrist3"
                    and np.array_equal(bad, expected_frames)
                    and angles.min() >= -180.156
                    and angles.max() <= upper
                    and np.max(np.abs(np.diff(angles))) < 0.22
                )

                if not known_discrepancy:
                    raise ValueError(
                        f"Unexpected MJCF limit violation: {name}"
                    )

                print(
                    f"  WARNING: {len(bad)} samples "
                    "outside original MJCF limits."
                )

                print(
                    "  Audited wrist3 discrepancy accepted "
                    "for offline visualization only."
                )

    return np.asarray(indices, dtype=int)


# ============================================================
# 5. Configure robot appearance
# ============================================================

def configure_visuals(model):

    # Light blue-gray robot body.
    model.geom_rgba[:, :3] = [
        0.84, 0.89, 0.94
    ]

    # Teal mechanical sections.
    if model.ngeom >= 7:

        model.geom_rgba[[0, 1, 4, 6], :3] = [
            0.18, 0.66, 0.74
        ]

    # Improve scene illumination.
    model.vis.headlight.ambient[:] = 0.65

    model.vis.headlight.diffuse[:] = 0.85


# ============================================================
# 6. Replay the recorded encoder positions
# ============================================================

def main():

    trajectory, gripper, fps = load_recording()

    limits = load_configured_limits()

    model, data = load_rb5()

    configure_visuals(model)

    indices = validate_trajectory(
        model,
        trajectory,
        limits,
    )

    # Convert recorded degrees into MuJoCo radians.
    # No clipping or angular wrapping is performed.
    q_rad = np.deg2rad(trajectory)

    # Initialize at the recorded starting pose.
    data.qpos[indices] = q_rad[0]

    mj.mj_forward(model, data)

    print("\n===== DASL SCRIPT 23C =====")
    print("Source: Taeuk's physical demonstration")
    print("Episode: 65")
    print("Frames:", len(trajectory))
    print("Frequency:", fps, "Hz")
    print("Duration:", round(len(trajectory) / fps, 2), "s")
    print("Playback speed:", PLAYBACK_SPEED)
    print("Original trajectory: PRESERVED")
    print("Original MJCF: UNCHANGED")
    print("Hardware commands: NONE")
    print("===========================\n")

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:

        # Position the camera around the working area.
        with viewer.lock():

            viewer.cam.lookat[:] = [
                0, -0.24, 0.36
            ]

            viewer.cam.distance = 1.55
            viewer.cam.azimuth = 155
            viewer.cam.elevation = -20

        # Allow time to inspect the starting configuration.
        viewer.sync()

        time.sleep(2.0)

        start = time.perf_counter()

        for frame, angles in enumerate(q_rad):

            if not viewer.is_running():
                return

            with viewer.lock():

                # Direct kinematic visualization.
                # No physics stepping or motor commands.
                data.qpos[indices] = angles

                data.time = frame / fps

                mj.mj_forward(model, data)

            viewer.sync()

            # Print progress once per recorded second.
            if frame % int(fps) == 0:

                print(
                    f"Frame {frame:4d}/{len(trajectory)} | "
                    f"Time {frame / fps:6.2f}s | "
                    f"Gripper {gripper[frame]:.3f}"
                )

            # Synchronize playback with the recording rate.
            deadline = (
                start
                + (frame + 1) / (fps * PLAYBACK_SPEED)
            )

            time.sleep(
                max(0.0, deadline - time.perf_counter())
            )

        print("\n===== REPLAY COMPLETE =====")
        print("Frames replayed:", len(trajectory))
        print("Hardware commands: NONE")
        print("Close the viewer to exit.")

        # Keep the final recorded pose visible.
        while viewer.is_running():

            viewer.sync()

            time.sleep(0.03)


if __name__ == "__main__":
    main()
