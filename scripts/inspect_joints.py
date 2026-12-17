"""Inspect joint types and limits of the RB5 robot."""

import mujoco as mj
import numpy as np

from rb5_model import load_rb5


def main():
    model, _ = load_rb5()

    print("\n===== RB5 JOINT INSPECTION =====")
    print(f"Total joints: {model.njnt}")
    print(f"Position coordinates: {model.nq}")
    print(f"Velocity coordinates: {model.nv}")

    for joint_id in range(model.njnt):
        name = mj.mj_id2name(
            model,
            mj.mjtObj.mjOBJ_JOINT,
            joint_id,
        )

        joint_type = mj.mjtJoint(int(model.jnt_type[joint_id])).name

        limited = bool(model.jnt_limited[joint_id])

        print(f"\nJoint {joint_id + 1}: {name}")
        print(f"  Type: {joint_type}")
        print(f"  Limited: {limited}")

        if limited:
            lower, upper = model.jnt_range[joint_id]

            if model.jnt_type[joint_id] == mj.mjtJoint.mjJNT_HINGE:
                lower = np.degrees(lower)
                upper = np.degrees(upper)
                print(f"  Range: {lower:.2f}° to {upper:.2f}°")
            else:
                print(f"  Range: {lower:.4f} to {upper:.4f}")


if __name__ == "__main__":
    main()
