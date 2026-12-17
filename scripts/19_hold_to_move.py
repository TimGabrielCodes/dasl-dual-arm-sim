"""DASL Script 19: Single-viewer, hold-to-move keyboard teleop.

Uses X11 XQueryKeymap, not GLFW event polling.
Reuses validated DASL simulation modules.
No hardware commands.
"""

import ctypes as C
import ctypes.util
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

DT = 0.02
SPEED = 20.0               # Virtual leader mm/s
MAX_OFFSET = 60.0          # Per-axis leader limit, mm
MIN_CLEARANCE = 50.0       # Sampled clearance, mm


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class X11Keyboard:
    """Poll held keys through a separate X11 display connection."""

    def __init__(self):
        library = ctypes.util.find_library("X11")
        if not library:
            raise RuntimeError("libX11 is unavailable")

        self.x = C.CDLL(library)

        self.x.XOpenDisplay.argtypes = [C.c_char_p]
        self.x.XOpenDisplay.restype = C.c_void_p

        self.x.XCloseDisplay.argtypes = [C.c_void_p]

        self.x.XQueryKeymap.argtypes = [
            C.c_void_p, C.c_void_p
        ]
        self.x.XQueryKeymap.restype = C.c_int

        self.x.XStringToKeysym.argtypes = [C.c_char_p]
        self.x.XStringToKeysym.restype = C.c_ulong

        self.x.XKeysymToKeycode.argtypes = [
            C.c_void_p, C.c_ulong
        ]
        self.x.XKeysymToKeycode.restype = C.c_uint

        self.x.XGetInputFocus.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_ulong),
            C.POINTER(C.c_int),
        ]
        self.x.XGetInputFocus.restype = C.c_int

        self.x.XFetchName.argtypes = [
            C.c_void_p,
            C.c_ulong,
            C.POINTER(C.c_void_p),
        ]
        self.x.XFetchName.restype = C.c_int

        self.x.XFree.argtypes = [C.c_void_p]
        self.x.XFree.restype = C.c_int

        self.display = self.x.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError(
                "Cannot connect to X11. "
                "Run MuJoCo through an X11 session."
            )

        names = {
            "w": "w", "a": "a", "s": "s", "d": "d",
            "up": "Up", "down": "Down",
            "left": "Left", "right": "Right",
            "space": "space",
        }

        self.codes = {}
        for name, symbol in names.items():
            keysym = self.x.XStringToKeysym(
                symbol.encode()
            )
            code = self.x.XKeysymToKeycode(
                self.display, keysym
            )
            if code == 0:
                raise RuntimeError(
                    f"Cannot map key: {symbol}"
                )
            self.codes[name] = code

    def read(self):
        window = C.c_ulong()
        revert = C.c_int()

        self.x.XGetInputFocus(
            self.display,
            C.byref(window),
            C.byref(revert),
        )

        title_ptr = C.c_void_p()
        title = ""

        if window.value not in (0, 1):
            result = self.x.XFetchName(
                self.display,
                window.value,
                C.byref(title_ptr),
            )
            if result and title_ptr.value:
                title = C.string_at(
                    title_ptr.value
                ).decode("utf-8", errors="replace")

        if title_ptr.value:
            self.x.XFree(title_ptr)

        # Fail closed if the focused X11 window cannot be
        # identified as the MuJoCo viewer.
        focused = "mujoco" in title.lower()

        if not focused:
            return set(), title

        state = C.create_string_buffer(32)
        self.x.XQueryKeymap(self.display, state)

        pressed = set()

        for name, code in self.codes.items():
            byte = state.raw[code // 8]
            mask = 1 << (code % 8)

            if byte & mask:
                pressed.add(name)

        return pressed, title

    def close(self):
        if self.display:
            self.x.XCloseDisplay(self.display)
            self.display = None


def configure_mounts(model):
    assert model.ngeom == 14

    for name, base_id, target_y in (
        ("left_link1", 0, -0.350),
        ("right_link1", 1, 0.350),
    ):
        root = mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, name
        )
        assert root >= 0

        shift = (
            target_y - float(model.body_pos[root, 1])
        )

        model.body_pos[root, 1] += shift
        model.geom_pos[base_id, 1] += shift


def clearance(model, data, monitor):
    contacts, distances = monitor.check_collisions(
        model, data
    )

    if not distances:
        raise RuntimeError("No inter-arm geometry pairs")

    arm_mm = distances[0][0] * 1000.0
    base_mm = float("inf")

    for geom_id in range(model.ngeom):
        body = model.body(
            int(model.geom_bodyid[geom_id])
        ).name

        if body.startswith("left_"):
            base_id = 1
        elif body.startswith("right_"):
            base_id = 0
        else:
            continue

        distance = float(
            mj.mj_geomDistance(
                model, data, base_id,
                geom_id, 10.0, np.zeros(6)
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

    configure_mounts(model)

    q0 = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    arms = {
        "left": script08.SimulatedArm(
            "LEFT",
            scene.get_joint_indices(model, "left_"),
            q0, settings
        ),
        "right": script08.SimulatedArm(
            "RIGHT",
            scene.get_joint_indices(model, "right_"),
            q0, settings
        ),
    }

    leaders = {
        side: script16.Leader(settings, arm.start)
        for side, arm in arms.items()
    }

    for leader in leaders.values():
        leader.clutch(True)

    data.qpos[:] = model.qpos0

    for arm in arms.values():
        arm.write_to_mujoco(data)

    mj.mj_forward(model, data)

    keyboard = X11Keyboard()

    print("\n===== DASL SCRIPT 19 =====")
    print("Hold W/S/A/D: left robot")
    print("Hold arrows: right robot")
    print("SPACE: pause movement")
    print("Click MuJoCo viewer to enable controls")
    print("Speed:", SPEED, "mm/s")
    print("Maximum leader offset: +/-", MAX_OFFSET, "mm")
    print("Hardware commands: NONE\n")

    minimum_arm = float("inf")
    minimum_base = float("inf")
    last_focus = None
    last_time = time.monotonic()
    stopped = False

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

            while viewer.is_running():
                tick = time.monotonic()
                elapsed = min(
                    max(tick - last_time, 0.0), DT
                )
                last_time = tick

                keys, focus_title = keyboard.read()
                focused = "mujoco" in focus_title.lower()

                if focused != last_focus:
                    print(
                        "Keyboard:",
                        "ACTIVE" if focused else "PAUSED",
                        "| Focus:", repr(focus_title),
                    )
                    last_focus = focused

                if stopped:
                    viewer.sync()
                    time.sleep(0.05)
                    continue

                if focused and "space" not in keys:
                    motions = {
                        "left": np.array([
                            int("d" in keys) - int("a" in keys),
                            0.0,
                            int("w" in keys) - int("s" in keys),
                        ]),
                        "right": np.array([
                            int("right" in keys)
                            - int("left" in keys),
                            0.0,
                            int("up" in keys)
                            - int("down" in keys),
                        ]),
                    }

                    for side, direction in motions.items():
                        magnitude = np.linalg.norm(direction)

                        if magnitude == 0:
                            continue

                        direction /= magnitude
                        leader = leaders[side]

                        candidate = (
                            leader.position
                            + direction * SPEED * elapsed
                        )

                        candidate = np.clip(
                            candidate,
                            -MAX_OFFSET,
                            MAX_OFFSET,
                        )

                        leader.move_to(candidate)

                # Keep a known accepted display pose.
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

                    contacts, arm_mm, base_mm = clearance(
                        model, data, script09
                    )

                    minimum_arm = min(
                        minimum_arm, arm_mm
                    )
                    minimum_base = min(
                        minimum_base, base_mm
                    )

                    if (
                        contacts
                        or arm_mm < MIN_CLEARANCE
                        or base_mm < MIN_CLEARANCE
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

                        for side, arm in arms.items():
                            arm.q = previous_q[side]
                            arm.write_to_mujoco(data)

                        mj.mj_forward(model, data)

                except Exception as exc:
                    stopped = True
                    print(
                        "CONTROLLER STOP:", repr(exc)
                    )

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

    finally:
        keyboard.close()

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
