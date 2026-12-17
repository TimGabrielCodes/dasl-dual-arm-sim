"""DASL Script 17: Interactive offline dual-RB5 teleoperation.

Terminal-controlled virtual leaders.
Reuses Taeuk's Mapper, TargetFollower, and Script 16 environment.
No hardware commands.
"""

import importlib.util
import queue
import sys
import threading
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAEUK = ROOT.parent / "rb5-lunchbox-packing"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TAEUK))


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_reader(commands):
    """Read terminal commands without blocking the viewer."""
    while True:
        try:
            line = input("DASL> ")
        except EOFError:
            commands.put("quit")
            return
        commands.put(line.strip())
        if line.strip().lower() == "quit":
            return


def main():
    script08 = load_script(
        "08_dual_cartesian_control.py", "dasl_script08"
    )
    script09 = load_script(
        "09_collision_monitor.py", "dasl_script09"
    )
    script16 = load_script(
        "16_dual_leader_teleop.py", "dasl_script16"
    )

    settings = script08.load_config()
    scene = script08.load_scene()
    model, data = scene.create_scene()

    assert model.ngeom == 14

    left_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "left_link1"
    )
    right_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "right_link1"
    )

    for root, base, y in (
        (left_root, 0, -0.350),
        (right_root, 1, 0.350),
    ):
        shift = y - float(model.body_pos[root, 1])
        model.body_pos[root, 1] += shift
        model.geom_pos[base, 1] += shift

    left_ids = scene.get_joint_indices(model, "left_")
    right_ids = scene.get_joint_indices(model, "right_")

    q0 = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    left_arm = script08.SimulatedArm(
        "LEFT", left_ids, q0, settings
    )
    right_arm = script08.SimulatedArm(
        "RIGHT", right_ids, q0, settings
    )

    left_leader = script16.Leader(
        settings, left_arm.start
    )
    right_leader = script16.Leader(
        settings, right_arm.start
    )

    arms = {"l": left_arm, "r": right_arm}
    leaders = {"l": left_leader, "r": right_leader}

    data.qpos[:] = model.qpos0
    left_arm.write_to_mujoco(data)
    right_arm.write_to_mujoco(data)
    mj.mj_forward(model, data)

    commands = queue.Queue()
    reader = threading.Thread(
        target=command_reader,
        args=(commands,),
        daemon=True,
    )
    reader.start()

    print("\n===== DASL SCRIPT 17 =====")
    print("Interactive virtual-leader control")
    print("Commands: l/r on, l/r off, l/r up/down MM")
    print("Other: status, quit")
    print("Hardware commands: NONE\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTPOINT
        ] = False
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTFORCE
        ] = False

        viewer.cam.lookat[:] = [0, 0, 0.4]
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        script16.add_floor(viewer)

        running = True
        minimum_clearance = float("inf")

        while viewer.is_running() and running:
            start = time.monotonic()

            while not commands.empty():
                parts = commands.get().lower().split()
                if not parts:
                    continue

                if parts[0] == "quit":
                    running = False
                    break

                if parts[0] == "status":
                    for side in ("l", "r"):
                        leader = leaders[side]
                        arm = arms[side]
                        actual, _ = arm.robot.tcp(arm.q)
                        print(
                            f"{arm.name}: "
                            f"clutch={leader.engaged}, "
                            f"target={np.round(leader.target, 2)}, "
                            f"actual={np.round(actual, 2)}"
                        )
                    print(
                        "Minimum observed clearance:",
                        round(minimum_clearance, 3), "mm"
                    )
                    continue

                if parts[0] not in leaders or len(parts) < 2:
                    print("Unknown command")
                    continue

                leader = leaders[parts[0]]
                action = parts[1]

                if action in ("on", "off"):
                    leader.clutch(action == "on")
                    print(
                        f"{parts[0].upper()} clutch: "
                        f"{'ON' if leader.engaged else 'OFF'}"
                    )
                    continue

                if action in ("up", "down") and len(parts) == 3:
                    try:
                        amount = float(parts[2])
                    except ValueError:
                        print("Invalid distance")
                        continue

                    if amount < 0 or amount > 50:
                        print("Use a distance from 0 to 50 mm")
                        continue

                    direction = 1 if action == "up" else -1
                    new_position = leader.position.copy()
                    new_position[2] += direction * amount
                    leader.move_to(new_position)

                    print(
                        f"{parts[0].upper()} leader moved "
                        f"{direction * amount:+.1f} mm"
                    )
                    continue

                print("Unknown command")

            if not running:
                break

            # Continue following accepted virtual-leader targets.
            left_arm.update(left_leader.target, settings)
            right_arm.update(right_leader.target, settings)

            left_arm.write_to_mujoco(data)
            right_arm.write_to_mujoco(data)

            contacts, distances = script09.check_collisions(
                model, data
            )

            if not distances:
                raise RuntimeError("No inter-arm geometry pairs")

            arm_clearance = distances[0][0] * 1000.0
            minimum_clearance = min(
                minimum_clearance, arm_clearance
            )

            opposite_base = float("inf")

            for geom_id in range(model.ngeom):
                name = model.body(
                    int(model.geom_bodyid[geom_id])
                ).name

                if name.startswith("left_"):
                    base_id = 1
                elif name.startswith("right_"):
                    base_id = 0
                else:
                    continue

                distance = float(
                    mj.mj_geomDistance(
                        model, data, base_id, geom_id,
                        10.0, np.zeros(6)
                    )
                ) * 1000.0

                opposite_base = min(opposite_base, distance)

            if (
                contacts
                or arm_clearance < 50.0
                or opposite_base < 50.0
            ):
                print(
                    "SAFETY STOP:",
                    f"arm={arm_clearance:.3f} mm,",
                    f"opposite_base={opposite_base:.3f} mm"
                )
                break

            viewer.sync()

            remaining = 0.02 - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)

    print("\nInteractive simulation ended.")
    print("Hardware commands: NONE")


if __name__ == "__main__":
    main()
