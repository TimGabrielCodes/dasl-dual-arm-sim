"""DASL 19B: Browser-controlled dual RB5 simulation.

Gradio provides XYZ target sliders.
MuJoCo and Taeuk's followers run on the main thread.
Only the simulation thread touches MuJoCo.
No hardware commands.
"""

import importlib.util
import queue
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

DT = 0.02
MIN_CLEARANCE_MM = 50.0

# Virtual-leader offsets in millimeters.
# These are NOT absolute robot TCP coordinates.
LIMIT_XY = 20.0
LIMIT_Z = 40.0


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(filename)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_mounts(model):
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
                model,
                data,
                base_id,
                geom_id,
                10.0,
                np.zeros(6),
            )
        ) * 1000.0

        base_mm = min(base_mm, distance)

    return len(contacts), arm_mm, base_mm


class Dashboard:
    def __init__(self):
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.state = {
            "status": "Starting simulation",
            "left": [0.0, 0.0, 0.0],
            "right": [0.0, 0.0, 0.0],
            "arm_clearance": None,
            "base_clearance": None,
        }

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def submit(self, lx, ly, lz, rx, ry, rz):
        values = np.array(
            [lx, ly, lz, rx, ry, rz],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            return "Rejected: non-finite target"

        limits = np.array([
            LIMIT_XY, LIMIT_XY, LIMIT_Z,
            LIMIT_XY, LIMIT_XY, LIMIT_Z,
        ])

        if np.any(np.abs(values) > limits):
            return "Rejected: target exceeds limits"

        self.commands.put((
            "targets",
            values[:3].copy(),
            values[3:].copy(),
        ))

        return "Targets submitted to simulation"

    def reset(self):
        self.commands.put((
            "targets",
            np.zeros(3),
            np.zeros(3),
        ))
        return (0.0,) * 6 + ("Reset requested",)

    def status(self):
        state = self.snapshot()
        return (
            f"**Simulation:** {state['status']}\n\n"
            f"**LEFT TCP displacement (mm):** "
            f"{np.round(state['left'], 2).tolist()}\n\n"
            f"**RIGHT TCP displacement (mm):** "
            f"{np.round(state['right'], 2).tolist()}\n\n"
            f"**Arm clearance:** "
            f"{state['arm_clearance']} mm\n\n"
            f"**Opposite-base clearance:** "
            f"{state['base_clearance']} mm"
        )


def build_ui(dashboard):
    with gr.Blocks(
        title="DASL Dual-RB5 Control"
    ) as demo:
        gr.Markdown(
            "# DASL Dual-RB5 Control\n"
            "Offline MuJoCo simulation · "
            "700 mm mounting separation · "
            "No hardware commands"
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Left RB5")
                lx = gr.Slider(
                    -LIMIT_XY, LIMIT_XY,
                    value=0, step=1,
                    label="Leader X offset (mm)"
                )
                ly = gr.Slider(
                    -LIMIT_XY, LIMIT_XY,
                    value=0, step=1,
                    label="Leader Y offset (mm)"
                )
                lz = gr.Slider(
                    -LIMIT_Z, LIMIT_Z,
                    value=0, step=1,
                    label="Leader Z offset (mm)"
                )

            with gr.Column():
                gr.Markdown("### Right RB5")
                rx = gr.Slider(
                    -LIMIT_XY, LIMIT_XY,
                    value=0, step=1,
                    label="Leader X offset (mm)"
                )
                ry = gr.Slider(
                    -LIMIT_XY, LIMIT_XY,
                    value=0, step=1,
                    label="Leader Y offset (mm)"
                )
                rz = gr.Slider(
                    -LIMIT_Z, LIMIT_Z,
                    value=0, step=1,
                    label="Leader Z offset (mm)"
                )

        with gr.Row():
            apply_button = gr.Button(
                "Apply Targets", variant="primary"
            )
            reset_button = gr.Button("Reset Targets")
            refresh_button = gr.Button("Refresh Status")

        message = gr.Textbox(
            label="Command result",
            interactive=False,
        )
        status = gr.Markdown(
            dashboard.status()
        )

        sliders = [lx, ly, lz, rx, ry, rz]

        apply_button.click(
            dashboard.submit,
            inputs=sliders,
            outputs=message,
        )

        reset_button.click(
            dashboard.reset,
            outputs=sliders + [message],
        )

        refresh_button.click(
            dashboard.status,
            outputs=status,
        )

        gr.Timer(0.5).tick(
            dashboard.status,
            outputs=status,
        )

    return demo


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
        settings.ready_pose.joints_deg,
        dtype=float,
    )

    arms = {
        "left": script08.SimulatedArm(
            "LEFT",
            scene.get_joint_indices(model, "left_"),
            q0, settings,
        ),
        "right": script08.SimulatedArm(
            "RIGHT",
            scene.get_joint_indices(model, "right_"),
            q0, settings,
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

    dashboard = Dashboard()
    demo = build_ui(dashboard)

    # Start the web server without blocking the main thread.
    # MuJoCo viewer remains on the main thread.
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=False,
        prevent_thread_lock=True,
        show_error=True,
    )

    print("\n===== DASL SCRIPT 19B =====")
    print("Dashboard: http://127.0.0.1:7860")
    print("MuJoCo viewer: separate visualization window")
    print("Hardware commands: NONE\n")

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

            dashboard.update(status="Ready")

            while viewer.is_running():
                tick = time.monotonic()

                # Only this thread modifies simulation state.
                while not dashboard.commands.empty():
                    command = dashboard.commands.get_nowait()

                    if command[0] != "targets":
                        continue

                    if stopped:
                        continue

                    leaders["left"].move_to(command[1])
                    leaders["right"].move_to(command[2])

                if not stopped:
                    previous_q = {
                        side: arm.q.copy()
                        for side, arm in arms.items()
                    }

                    try:
                        for side, arm in arms.items():
                            arm.update(
                                leaders[side].target,
                                settings,
                            )
                            arm.write_to_mujoco(data)

                        contacts, arm_mm, base_mm = clearance(
                            model, data, script09
                        )

                        if (
                            contacts
                            or arm_mm < MIN_CLEARANCE_MM
                            or base_mm < MIN_CLEARANCE_MM
                        ):
                            raise RuntimeError(
                                "Clearance threshold violated: "
                                f"arm={arm_mm:.3f} mm, "
                                f"base={base_mm:.3f} mm"
                            )

                        positions = {}

                        for side, arm in arms.items():
                            tcp, _ = arm.robot.tcp(arm.q)
                            positions[side] = (
                                tcp - arm.start
                            ).round(3).tolist()

                        dashboard.update(
                            status="Running",
                            left=positions["left"],
                            right=positions["right"],
                            arm_clearance=round(
                                arm_mm, 3
                            ),
                            base_clearance=round(
                                base_mm, 3
                            ),
                        )

                    except Exception as exc:
                        stopped = True

                        # Restore last accepted displayed pose.
                        # Controller internals may have advanced,
                        # so stop permanently until restart.
                        for side, arm in arms.items():
                            arm.q = previous_q[side]
                            arm.write_to_mujoco(data)

                        mj.mj_forward(model, data)

                        dashboard.update(
                            status=f"STOPPED: {exc}"
                        )
                        print("SIMULATION STOP:", exc)

                viewer.sync()

                remaining = DT - (
                    time.monotonic() - tick
                )
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        dashboard.update(status="Viewer closed")
        demo.close()

    print("Simulation ended. Hardware commands: NONE")


if __name__ == "__main__":
    main()
