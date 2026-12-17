"""Validate an RB5 joint trajectory against MJCF limits."""

from pathlib import Path

import numpy as np

from rb5_model import load_rb5


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY_PATH = ROOT / "outputs" / "rb5_trajectory.npy"


def main():
    model, _ = load_rb5()
    trajectory = np.load(TRAJECTORY_PATH, allow_pickle=False)

    if trajectory.ndim != 2 or trajectory.shape[1] != model.njnt:
        raise ValueError(
            f"Expected (frames, {model.njnt}), received {trajectory.shape}"
        )

    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectory contains NaN or infinity.")

    print("\n===== RB5 TRAJECTORY VALIDATION =====")
    print(f"Frames: {len(trajectory)}")

    angles = np.radians(trajectory)
    violations = 0

    for joint_id in range(model.njnt):
        name = model.joint(joint_id).name

        minimum = angles[:, joint_id].min()
        maximum = angles[:, joint_id].max()

        if model.jnt_limited[joint_id]:
            lower, upper = model.jnt_range[joint_id]
            valid = minimum >= lower and maximum <= upper
        else:
            valid = True

        print(
            f"{name:10s} "
            f"min={np.degrees(minimum):8.2f}° "
            f"max={np.degrees(maximum):8.2f}° "
            f"{'PASS' if valid else 'FAIL'}"
        )

        if not valid:
            violations += 1

    print("\nResult:", "PASSED" if violations == 0 else "FAILED")

    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
