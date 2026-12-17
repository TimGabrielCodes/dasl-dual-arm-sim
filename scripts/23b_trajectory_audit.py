"""DASL Script 23B — Audit Taeuk's recorded joint trajectory.

Compare recorded physical robot joint angles against
the official RB5-850E MuJoCo model.

No trajectory modifications.
No hardware commands.
"""

from pathlib import Path

import mujoco as mj
import numpy as np

from rb5_model import load_rb5


ROOT = Path(__file__).resolve().parents[1]

EPISODE = ROOT / "outputs" / "taeuk_episode_065.npz"

JOINT_NAMES = (
    "base",
    "shoulder",
    "elbow",
    "wrist1",
    "wrist2",
    "wrist3",
)


def main():

    # Load the original recorded demonstration.
    with np.load(EPISODE, allow_pickle=False) as recording:
        trajectory = recording["joints_deg"]
        fps = float(recording["fps"].item())

    # Load the official MuJoCo model.
    model, data = load_rb5()

    print("\n===== DASL SCRIPT 23B =====")
    print("Episode: 65")
    print("Frames:", len(trajectory))
    print("Frequency:", fps, "Hz")
    print("MuJoCo:", mj.__version__)

    print("\n===== JOINT LIMIT AUDIT =====")

    for column, name in enumerate(JOINT_NAMES):

        joint_id = mj.mj_name2id(
            model,
            mj.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Missing joint: {name}")

        angles = trajectory[:, column]

        lower, upper = np.degrees(
            model.jnt_range[joint_id]
        )

        # Identify recorded samples outside model limits.
        violations = np.flatnonzero(
            (angles < lower) | (angles > upper)
        ) if model.jnt_limited[joint_id] else np.array([])

        print(f"\n{name.upper()}")
        print(f"  Model minimum:    {lower:.4f}°")
        print(f"  Model maximum:    {upper:.4f}°")
        print(f"  Recorded minimum: {angles.min():.4f}°")
        print(f"  Recorded maximum: {angles.max():.4f}°")
        print(f"  Violating frames: {len(violations)}")

        # Measure consecutive joint changes to detect
        # discontinuities or angle wrapping.
        steps = np.abs(np.diff(angles))

        print(f"  Maximum step:     {steps.max():.4f}°")

        if len(violations):

            first = int(violations[0])
            last = int(violations[-1])

            print(f"  First violation:  {first}")
            print(f"  Last violation:   {last}")
            print(f"  First value:      {angles[first]:.4f}°")

            print("  Status: OUTSIDE MODEL LIMITS")

        else:
            print("  Status: PASSED")

    # Inspect wrist3 around the original failure.
    print("\n===== WRIST3 DETAIL =====")

    for frame in range(145, min(165, len(trajectory))):

        angle = trajectory[frame, 5]

        print(
            f"Frame {frame:4d} | "
            f"Time {frame / fps:7.3f} s | "
            f"Wrist3 {angle:10.4f}°"
        )

    print("\n===== INITIAL JOINTS =====")
    print(trajectory[0].round(4))

    print("\n===== FINAL JOINTS =====")
    print(trajectory[-1].round(4))

    print("\nOriginal trajectory unchanged.")
    print("Original MuJoCo model unchanged.")
    print("Hardware commands: NONE")
    print("===========================\n")


if __name__ == "__main__":
    main()
