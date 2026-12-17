"""DASL 18B: Single-window keyboard teleoperation.

MuJoCo viewer keyboard callback, independent virtual leaders,
Taeuk mapping/follower, and sampled collision monitoring.

Simulation only. No hardware commands.
"""

import importlib.util
import queue
import sys
import time
from pathlib import Path

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

DT = 0.02
STEP_MM = 5.0
CLEARANCE_MM = 50.0


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(filename)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_mounting(model):
    assert model.ngeom == 14

    for name, base_id, y in (
        ("left_link1", 0, -0.350),
        ("right_link1", 1, 0.350),
    ):
        root = mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, name
        )
        assert root >= 0

        shift = y - float(model.body_pos[root, 1])
        model.body_pos[root, 1] += shift
        model.geom_pos[base_id, 1] += shift


def measure_clearance(model, data, script09):
    contacts, distances = script09.check_collisions(
        model, data
    )

    if not distances:
        raise RuntimeError("No inter-arm geometry pairs")

    arm_mm = distances[0][0] * 1000.0
    base_mm = float("inf")

    for geom_id in range(model.ngeom):
        body_name = model.body(
            int(model.geom_bodyid[geom_id])
        ).name

        if body_name.startswith("left_"):
            opposite_base = 1
        elif body_name.startswith("right_"):
            opposite_base = 0
        else:
            continue

        distance = float(
            mj.mj_geomDistance(
                model,
                data,
                opposite_base,
                geom_id,
                10.0,
                np.zeros(6),
            )
        ) * 1000.0

        base_mm = min(base_mm, distance)

    return len(contacts), arm_mm, base_mm


def main():
    script08 = load_script(
        "08_dual_cartesian_control.py", "dasl08"
    )
    script09 = load_script(
        "09_collision_monitor.py", "dasl09"
    )
    script16 = load_script(
        "16_dual_leader_teleop.py", "dasl16"
    )

    settings = script08.load_config()
    scene = script08.load_scene()

    model, data = scene.create_scene()
    configure_mounting(model)

    q0 = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    arms = {
        "left": script08.SimulatedArm(
            "LEFT",
            scene.get_joint_indices(model, "left_"),
            q0,
            settings,
        ),
        "right": script08.SimulatedArm(
            "RIGHT",
            scene.get_joint_indices(model, "right_"),
            q0,
            settings,
        ),
    }

    leaders = {
        side: script16.Leader(settings, arm.start)
        for side, arm in arms.items()
    }

    data.qpos[:] = model.qpos0

    for arm in arms.values():
        arm.write_to_mujoco(data)

    mj.mj_forward(model, data)

    # Callback may execute on the viewer thread.
    # Queue key codes; process them on the main thread.
    key_queue = queue.Queue()

    def on_key(keycode):
        key_queue.put(keycode)

    commands = {
        glfw.KEY_W: ("left", np.array([0, 0, 1])),
        glfw.KEY_S: ("left", np.array([0, 0, -1])),
        glfw.KEY_A: ("left", np.array([-1, 0, 0])),
        glfw.KEY_D: ("left", np.array([1, 0, 0])),
        glfw.KEY_UP: ("right", np.array([0, 0, 1])),
        glfw.KEY_DOWN: ("right", np.array([0, 0, -1])),
        glfw.KEY_LEFT: ("right", np.array([-1, 0, 0])),
        glfw.KEY_RIGHT: ("right", np.array([1, 0, 0])),
    }

    print("\n===== DASL SCRIPT 18B =====")
    print("ONE MuJoCo window")
    print("Click the viewer to give it keyboard focus")
    print("LEFT: W/S, A/D")
    print("RIGHT: Arrow keys")
    print("1/2: Toggle left/right clutch")
    print("P: Status | ESC: Close viewer")
    print("Step:", STEP_MM, "mm")
    print("Hardware commands: NONE\n")

    minimum_arm = float("inf")
    minimum_base = float("inf")
    stopped = False

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=on_key,
    ) as viewer:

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

        while viewer.is_running():
            tick = time.monotonic()

            while not key_queue.empty():
                key = key_queue.get_nowait()

                if key == glfw.KEY_1:
                    leader = leaders["left"]
                    leader.clutch(not leader.engaged)
                    print("LEFT clutch:", leader.engaged)

                elif key == glfw.KEY_2:
                    leader = leaders["right"]
                    leader.clutch(not leader.engaged)
                    print("RIGHT clutch:", leader.engaged)

                elif key == glfw.KEY_P:
                    for side, arm in arms.items():
                        actual, _ = arm.robot.tcp(arm.q)
                        leader = leaders[side]

                        print(
                            side.upper(),
                            "clutch=", leader.engaged,
                            "target=", np.round(
                                leader.target, 2
                            ),
                            "actual=", np.round(
                                actual, 2
                            ),
                        )

                    print(
                        "Minimum arm clearance:",
                        round(minimum_arm, 3), "mm"
                    )

                elif key in commands:
                    side, direction = commands[key]
                    leader = leaders[side]

                    if not leader.engaged:
                        print(
                            side.upper(),
                            "clutch OFF: movement ignored"
                        )
                        continue

                    leader.move_to(
                        leader.position + direction * STEP_MM
                    )

                    print(
                        side.upper(),
                        "leader step:",
                        direction * STEP_MM,
                    )

            if stopped:
                viewer.sync()
                time.sleep(0.05)
                continue

            # Save a known accepted display pose.
            previous_q = {
                side: arm.q.copy()
                for side, arm in arms.items()
            }

            try:
                for side, arm in arms.items():
                    arm.update(
                        leaders[side].target, settings
                    )
                    arm.write_to_mujoco(data)

                contacts, arm_mm, base_mm = (
                    measure_clearance(
                        model, data, script09
                    )
                )

                minimum_arm = min(
                    minimum_arm, arm_mm
                )
                minimum_base = min(
                    minimum_base, base_mm
                )

                if (
                    contacts
                    or arm_mm < CLEARANCE_MM
                    or base_mm < CLEARANCE_MM
                ):
                    stopped = True

                    print("\nSAFETY STOP")
                    print(
                        "Arm clearance:",
                        round(arm_mm, 3), "mm"
                    )
                    print(
                        "Opposite-base clearance:",
                        round(base_mm, 3), "mm"
                    )

                    # Restore accepted displayed joint positions.
                    # We stop permanently rather than trying to
                    # resume with potentially advanced follower state.
                    for side, arm in arms.items():
                        arm.q = previous_q[side]
                        arm.write_to_mujoco(data)

                    mj.mj_forward(model, data)

            except Exception as exc:
                stopped = True
                print("CONTROLLER STOP:", repr(exc))

                for side, arm in arms.items():
                    arm.q = previous_q[side]
                    arm.write_to_mujoco(data)

                mj.mj_forward(model, data)

            viewer.sync()

            remaining = DT - (
                time.monotonic() - tick
            )
            if remaining > 0:
                time.sleep(remaining)

    print("\n===== SESSION ENDED =====")
    print(
        "Minimum arm clearance:",
        round(minimum_arm, 3), "mm"
    )
    print(
        "Minimum opposite-base clearance:",
        round(minimum_base, 3), "mm"
    )
    print("Hardware commands: NONE")


if __name__ == "__main__":
    main()
