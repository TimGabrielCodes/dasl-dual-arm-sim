"""DASL Script 14: Dual RB5 mounting-base collision validation.

700 mm experimental spacing.
Reuses Script 08's Cartesian controller and Script 09's collision checks.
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

FRAMES = 200
CLEARANCE_MM = 50.0


def load_script(filename, name):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_mounting(model):
    """Move each arm and its mounting base to 700 mm spacing."""

    left_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "left_link1"
    )
    right_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "right_link1"
    )

    assert left_root >= 0 and right_root >= 0
    assert model.ngeom == 14
    assert int(model.geom_bodyid[0]) == 0
    assert int(model.geom_bodyid[1]) == 0

    left_shift = -0.350 - float(model.body_pos[left_root, 1])
    right_shift = 0.350 - float(model.body_pos[right_root, 1])

    model.body_pos[left_root, 1] += left_shift
    model.body_pos[right_root, 1] += right_shift

    model.geom_pos[0, 1] += left_shift
    model.geom_pos[1, 1] += right_shift

    print("Mounting separation: 700 mm")
    print("Left base:", np.round(model.geom_pos[0], 4))
    print("Right base:", np.round(model.geom_pos[1], 4))


def geom_distance_mm(model, data, a, b):
    """Return signed distance between two MuJoCo geoms in mm."""

    distance = mj.mj_geomDistance(
        model, data, a, b, 10.0, np.zeros(6)
    )
    return float(distance) * 1000.0


def check_bases(model, data):
    """Measure opposite-base and own-base proximity."""

    opposite = []
    own = []

    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        name = model.body(body_id).name

        if name.startswith("left_"):
            opposite.append(
                (geom_distance_mm(model, data, 1, geom_id),
                 "right_base", name)
            )
            own.append(
                (geom_distance_mm(model, data, 0, geom_id),
                 "left_base", name)
            )

        elif name.startswith("right_"):
            opposite.append(
                (geom_distance_mm(model, data, 0, geom_id),
                 "left_base", name)
            )
            own.append(
                (geom_distance_mm(model, data, 1, geom_id),
                 "right_base", name)
            )

    return min(opposite), min(own)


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
    configure_mounting(model)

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

    minimum_arm = (float("inf"), "", "")
    minimum_base = (float("inf"), "", "")
    minimum_own = (float("inf"), "", "")

    arm_frame = None
    base_frame = None

    print("\n===== DASL SCRIPT 14 =====")
    print("Frames:", FRAMES)
    print("Clearance threshold:", CLEARANCE_MM, "mm")
    print("Hardware commands: NONE")
    print("==========================\n")

    for frame in range(FRAMES):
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

        left.update(left_desired, settings)
        right.update(right_desired, settings)

        left.write_to_mujoco(data)
        right.write_to_mujoco(data)

        contacts, distances = script09.check_collisions(
            model, data
        )

        if not distances:
            raise RuntimeError("No inter-arm geoms found.")

        arm_distance_m, arm_a, arm_b = distances[0]
        arm_clearance = arm_distance_m * 1000.0

        opposite, own = check_bases(model, data)

        if arm_clearance < minimum_arm[0]:
            minimum_arm = (arm_clearance, arm_a, arm_b)
            arm_frame = frame

        if opposite[0] < minimum_base[0]:
            minimum_base = opposite
            base_frame = frame

        if own[0] < minimum_own[0]:
            minimum_own = own

        if (
            contacts
            or arm_clearance < CLEARANCE_MM
            or opposite[0] < CLEARANCE_MM
        ):
            raise RuntimeError(
                f"COLLISION STOP at frame {frame}: "
                f"arm={arm_clearance:.3f} mm, "
                f"opposite_base={opposite[0]:.3f} mm, "
                f"contacts={len(contacts)}"
            )

        if frame % 25 == 0:
            print(
                f"Frame {frame:3d} | "
                f"arm {arm_clearance:8.3f} mm | "
                f"opposite base {opposite[0]:8.3f} mm | "
                f"contacts {len(contacts)}"
            )

    print("\n===== SCRIPT 14 RESULTS =====")
    print("Frames completed:", FRAMES)

    print("\nMinimum arm-to-arm clearance:")
    print(round(minimum_arm[0], 3), "mm")
    print("Pair:", minimum_arm[1:])
    print("Frame:", arm_frame)

    print("\nMinimum opposite-base clearance:")
    print(round(minimum_base[0], 3), "mm")
    print("Pair:", minimum_base[1:])
    print("Frame:", base_frame)

    print("\nMinimum own-base distance:")
    print(round(minimum_own[0], 3), "mm")
    print("Pair:", minimum_own[1:])
    print("Own-base proximity is diagnostic only.")

    for arm in (left, right):
        final, _ = arm.robot.tcp(arm.q)
        print(
            f"{arm.name} displacement (mm):",
            np.round(final - arm.start, 3)
        )

    print("\nTrajectory clearance check: PASSED")
    print("Hardware commands: NONE")
    print("=============================\n")


if __name__ == "__main__":
    main()
