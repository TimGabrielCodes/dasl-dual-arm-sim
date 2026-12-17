"""DASL Script 18: Keyboard-controlled dual RB5 simulation.

GLFW keyboard window + MuJoCo passive viewer.
Reuses Taeuk's Mapper, TargetFollower and DASL Script 16.
Simulation only. No hardware commands.
"""

import importlib.util
import sys
import time
from pathlib import Path

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAEUK = ROOT.parent / "rb5-lunchbox-packing"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TAEUK))

DT = 0.02
SPEED_MM_S = 20.0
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

    for name, base, target_y in (
        ("left_link1", 0, -0.350),
        ("right_link1", 1, 0.350),
    ):
        root = mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, name
        )
        assert root >= 0
        assert int(model.geom_bodyid[base]) == 0

        shift = target_y - float(model.body_pos[root, 1])
        model.body_pos[root, 1] += shift
        model.geom_pos[base, 1] += shift


def clearance(model, data, script09):
    contacts, distances = script09.check_collisions(
        model, data
    )

    if not distances:
        raise RuntimeError("No inter-arm geometry pairs")

    arm_mm = distances[0][0] * 1000.0
    base_mm = float("inf")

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

    left = script08.SimulatedArm(
        "LEFT",
        scene.get_joint_indices(model, "left_"),
        q0,
        settings,
    )
    right = script08.SimulatedArm(
        "RIGHT",
        scene.get_joint_indices(model, "right_"),
        q0,
        settings,
    )

    leaders = {
        "left": script16.Leader(settings, left.start),
        "right": script16.Leader(settings, right.start),
    }

    arms = {"left": left, "right": right}

    data.qpos[:] = model.qpos0
    left.write_to_mujoco(data)
    right.write_to_mujoco(data)
    mj.mj_forward(model, data)

    # Keep GLFW input handling on the main thread.
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")

    glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
    glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)

    window = glfw.create_window(
        520, 160,
        "DASL Keyboard Controller - Focus Here",
        None, None,
    )

    if window is None:
        glfw.terminate()
        raise RuntimeError("Keyboard window creation failed")

    print("\n===== DASL SCRIPT 18 =====")
    print("Focus the DASL Keyboard Controller window")
    print("LEFT: W/S up/down, A/D inward/outward")
    print("RIGHT: arrows up/down/inward/outward")
    print("1: left clutch | 2: right clutch")
    print("SPACE: pause | ESC: exit")
    print("Speed:", SPEED_MM_S, "mm/s")
    print("Hardware commands: NONE\n")

    previous_keys = set()
    minimum_arm = float("inf")
    minimum_base = float("inf")

    try:
        with mujoco.viewer.launch_passive(
            model, data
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

            keys_to_check = (
                glfw.KEY_W, glfw.KEY_S,
                glfw.KEY_A, glfw.KEY_D,
                glfw.KEY_UP, glfw.KEY_DOWN,
                glfw.KEY_LEFT, glfw.KEY_RIGHT,
                glfw.KEY_1, glfw.KEY_2,
                glfw.KEY_SPACE, glfw.KEY_ESCAPE,
            )

            while (
                viewer.is_running()
                and not glfw.window_should_close(window)
            ):
                tick = time.monotonic()
                glfw.poll_events()

                keys = {
                    key for key in keys_to_check
                    if glfw.get_key(window, key) == glfw.PRESS
                }

                newly_pressed = keys - previous_keys
                previous_keys = keys

                if glfw.KEY_ESCAPE in keys:
                    break

                if glfw.KEY_1 in newly_pressed:
                    leader = leaders["left"]
                    leader.clutch(not leader.engaged)
                    print("LEFT clutch:", leader.engaged)

                if glfw.KEY_2 in newly_pressed:
                    leader = leaders["right"]
                    leader.clutch(not leader.engaged)
                    print("RIGHT clutch:", leader.engaged)

                # Movement is paused while SPACE is held.
                if glfw.KEY_SPACE not in keys:
                    delta = SPEED_MM_S * DT

                    movements = {
                        "left": np.array([
                            float(glfw.KEY_D in keys)
                            - float(glfw.KEY_A in keys),
                            0.0,
                            float(glfw.KEY_W in keys)
                            - float(glfw.KEY_S in keys),
                        ]),
                        "right": np.array([
                            float(glfw.KEY_RIGHT in keys)
                            - float(glfw.KEY_LEFT in keys),
                            0.0,
                            float(glfw.KEY_UP in keys)
                            - float(glfw.KEY_DOWN in keys),
                        ]),
                    }

                    for side, movement in movements.items():
                        norm = np.linalg.norm(movement)

                        if norm > 0:
                            movement = movement / norm
                            leader = leaders[side]
                            leader.move_to(
                                leader.position + movement * delta
                            )

                # Save accepted state for diagnostic rollback.
                previous_q = {
                    side: arm.q.copy()
                    for side, arm in arms.items()
                }

                for side in ("left", "right"):
                    arms[side].update(
                        leaders[side].target, settings
                    )
                    arms[side].write_to_mujoco(data)

                contacts, arm_mm, base_mm = clearance(
                    model, data, script09
                )

                minimum_arm = min(minimum_arm, arm_mm)
                minimum_base = min(minimum_base, base_mm)

                if (
                    contacts
                    or arm_mm < CLEARANCE_MM
                    or base_mm < CLEARANCE_MM
                ):
                    # Restore joint positions for display,
                    # then terminate the simulation.
                    for side, arm in arms.items():
                        arm.q = previous_q[side]
                        arm.write_to_mujoco(data)

                    mj.mj_forward(model, data)
                    viewer.sync()

                    print("\nCOLLISION THRESHOLD STOP")
                    print("Inter-arm:", round(arm_mm, 3), "mm")
                    print("Opposite base:", round(base_mm, 3), "mm")
                    break

                viewer.sync()

                remaining = DT - (
                    time.monotonic() - tick
                )
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        glfw.destroy_window(window)
        glfw.terminate()

    print("\n===== SESSION ENDED =====")
    print("Minimum inter-arm:", round(minimum_arm, 3), "mm")
    print("Minimum opposite-base:", round(minimum_base, 3), "mm")
    print("Hardware commands: NONE")


if __name__ == "__main__":
    main()
