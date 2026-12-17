"""DASL Script 10: Collision monitoring across dual-arm motion.

Reuses:
- Script 08: Taeuk's Cartesian planning and simulated RB5 arms
- Script 09: MuJoCo collision and geometry-distance checks

Kinematic simulation only. No hardware commands.
"""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

CLEARANCE_MM = 50.0
FRAMES = 200


def load_script(filename, module_name):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    script08 = load_script(
        "08_dual_cartesian_control.py", "dasl_script08"
    )
    script09 = load_script(
        "09_collision_monitor.py", "dasl_script09"
    )

    settings = script08.load_config()
    scene = script08.load_scene()

    model, data = scene.create_scene()

    # Experimental 700 mm mounting separation.
    # Preserve the original scene and root-body heights.
    left_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "left_link1"
    )
    right_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "right_link1"
    )

    assert left_root >= 0 and right_root >= 0

    model.body_pos[left_root, 1] = -0.350
    model.body_pos[right_root, 1] = +0.350

    print("Experimental mounting separation: 700 mm")


    left_ids = scene.get_joint_indices(model, "left_")
    right_ids = scene.get_joint_indices(model, "right_")

    q0 = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    left = script08.SimulatedArm(
        "LEFT", left_ids, q0, settings
    )
    right = script08.SimulatedArm(
        "RIGHT", right_ids, q0, settings
    )

    data.qpos[:] = model.qpos0
    left.write_to_mujoco(data)
    right.write_to_mujoco(data)

    minimum = float("inf")
    minimum_frame = None
    minimum_pair = None
    completed = 0

    print("\n===== DASL SCRIPT 10 =====")
    print("Trajectory-wide collision monitoring")
    print("Frames requested:", FRAMES)
    print("Clearance threshold:", CLEARANCE_MM, "mm")
    print("Hardware commands: NONE")
    print("==========================\n")

    for frame in range(FRAMES):
        # Match the independent Cartesian targets from Script 08.
        left_height = 20.0 * min(frame / 60.0, 1.0)
        right_height = 15.0 * min(
            max(frame - 70, 0) / 60.0, 1.0
        )

        left_desired = left.start + np.array(
            [0.0, 0.0, left_height]
        )
        right_desired = right.start + np.array(
            [0.0, 0.0, right_height]
        )

        # Save the accepted state so a failed candidate can
        # be rejected without committing the new configuration.
        left_q_previous = left.q.copy()
        right_q_previous = right.q.copy()
        left_follower_previous = (
            left.follower.target.copy(),
            left.follower.yaw,
        )
        right_follower_previous = (
            right.follower.target.copy(),
            right.follower.yaw,
        )

        left.update(left_desired, settings)
        right.update(right_desired, settings)

        left.write_to_mujoco(data)
        right.write_to_mujoco(data)

        # mj_forward is called inside check_collisions.
        contacts, distances = script09.check_collisions(
            model, data
        )

        if not distances:
            raise RuntimeError(
                "No inter-arm geometry pairs available."
            )

        distance_m, name_a, name_b = distances[0]
        clearance_mm = distance_m * 1000.0

        if clearance_mm < minimum:
            minimum = clearance_mm
            minimum_frame = frame
            minimum_pair = (name_a, name_b)

        if contacts or clearance_mm < CLEARANCE_MM:
            # Restore accepted joint configurations.
            left.q = left_q_previous
            right.q = right_q_previous

            # Restore the previous follower targets.
            left.follower.target = left_follower_previous[0]
            left.follower.yaw = left_follower_previous[1]

            right.follower.target = right_follower_previous[0]
            right.follower.yaw = right_follower_previous[1]

            left.write_to_mujoco(data)
            right.write_to_mujoco(data)
            mj.mj_forward(model, data)

            raise RuntimeError(
                f"COLLISION SAFETY STOP at frame {frame}: "
                f"clearance={clearance_mm:.3f} mm, "
                f"contacts={len(contacts)}, "
                f"pair={name_a}/{name_b}"
            )

        completed += 1

        if frame % 25 == 0:
            print(
                f"Frame {frame:3d} | "
                f"clearance {clearance_mm:8.3f} mm | "
                f"contacts {len(contacts)}"
            )

    print("\n===== SCRIPT 10 RESULTS =====")
    print("Frames completed:", completed)
    print("Minimum clearance:", round(minimum, 3), "mm")
    print("Minimum at frame:", minimum_frame)
    print("Closest pair:", " / ".join(minimum_pair))

    for arm in (left, right):
        final, _ = arm.robot.tcp(arm.q)
        print(
            f"{arm.name} displacement (mm):",
            np.round(final - arm.start, 3),
        )

    print("Clearance threshold:", CLEARANCE_MM, "mm")
    print("Trajectory collision check: PASSED")
    print("Hardware commands: NONE")
    print("=============================\n")


if __name__ == "__main__":
    main()
