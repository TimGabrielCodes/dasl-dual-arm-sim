"""Animated dual-RB5 progress viewer.

Reuses validated Cartesian control and collision monitoring.
Offline MuJoCo visualization only.
"""

import importlib.util
import sys
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

FRAMES = 200
DT = 0.08
CLEARANCE_MM = 50.0


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {filename}")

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

    # Move both arms and their mounting bases together.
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

    left_shift = -0.350 - model.body_pos[left_root, 1]
    right_shift = 0.350 - model.body_pos[right_root, 1]

    model.body_pos[left_root, 1] += left_shift
    model.body_pos[right_root, 1] += right_shift
    model.geom_pos[0, 1] += left_shift
    model.geom_pos[1, 1] += right_shift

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
    mj.mj_forward(model, data)

    print("\n===== DASL ANIMATED PROGRESS VIEWER =====")
    print("Mounting separation: 700 mm")
    print("Left movement: +20 mm Z")
    print("Right movement: +15 mm Z")
    print("Simulation only. No hardware commands.")
    print("Close the MuJoCo viewer to exit.\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTPOINT
        ] = False
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTFORCE
        ] = False

        # Give time to inspect the starting configuration.
        for _ in range(65):
            if not viewer.is_running():
                return
            viewer.sync()
            time.sleep(DT)

        minimum = float("inf")

        for frame in range(FRAMES):
            if not viewer.is_running():
                return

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

            arm_clearance = distances[0][0] * 1000.0
            minimum = min(minimum, arm_clearance)

            # Check opposite mounting bases as in Script 14.
            opposite_min = float("inf")

            for geom_id in range(model.ngeom):
                body_name = model.body(
                    int(model.geom_bodyid[geom_id])
                ).name

                if body_name.startswith("left_"):
                    base_id = 1
                elif body_name.startswith("right_"):
                    base_id = 0
                else:
                    continue

                distance = float(
                    mj.mj_geomDistance(
                        model, data, base_id, geom_id,
                        10.0, np.zeros(6)
                    )
                ) * 1000.0

                opposite_min = min(opposite_min, distance)

            if (
                contacts
                or arm_clearance < CLEARANCE_MM
                or opposite_min < CLEARANCE_MM
            ):
                raise RuntimeError(
                    f"SAFETY STOP at frame {frame}: "
                    f"arm={arm_clearance:.3f} mm, "
                    f"opposite_base={opposite_min:.3f} mm"
                )

            viewer.sync()
            time.sleep(DT)

        print("\n===== ANIMATION COMPLETE =====")
        print("Frames:", FRAMES)
        print("Minimum arm clearance:", round(minimum, 3), "mm")

        for arm in (left, right):
            final, _ = arm.robot.tcp(arm.q)
            print(
                f"{arm.name} displacement (mm):",
                np.round(final - arm.start, 3)
            )

        print("Collision-monitored replay: PASSED")
        print("Hardware commands: NONE\n")

        # Keep the final pose visible.
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
