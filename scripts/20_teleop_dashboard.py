"""DASL Script 20: Interactive dashboard and trajectory recorder.

Reuses Script 19B's simulation helpers and Script 16's
virtual leaders. No hardware commands.
"""

import csv
import importlib.util
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

DT = 0.02
CLEARANCE_MM = 50.0
MAX_XY = 20.0
MAX_Z = 40.0


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Control:
    def __init__(self):
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.state = {
            "mode": "Starting",
            "paused": False,
            "recording": False,
            "frames": 0,
            "left": [0, 0, 0],
            "right": [0, 0, 0],
            "arm_mm": None,
            "base_mm": None,
            "file": "",
        }

    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def send_targets(self, *values):
        values = np.asarray(values, dtype=float)
        limits = np.array([
            MAX_XY, MAX_XY, MAX_Z,
            MAX_XY, MAX_XY, MAX_Z,
        ])

        if (
            values.shape != (6,)
            or not np.all(np.isfinite(values))
            or np.any(np.abs(values) > limits)
        ):
            return "Target rejected: outside configured limits"

        self.commands.put(("targets", values.copy()))
        return "Targets queued"

    def command(self, name):
        self.commands.put((name, None))
        return f"{name.upper()} requested"

    def reset(self):
        self.commands.put(("targets", np.zeros(6)))
        return (0.0,) * 6 + ("Return-to-start requested",)

    def telemetry(self):
        s = self.snapshot()
        return (
            f"### Simulation: {s['mode']}\n"
            f"**Paused:** {s['paused']}  \n"
            f"**Recording:** {s['recording']}  \n"
            f"**Recorded frames:** {s['frames']}  \n\n"
            f"**Left TCP displacement (mm):** "
            f"`{s['left']}`  \n"
            f"**Right TCP displacement (mm):** "
            f"`{s['right']}`  \n\n"
            f"**Arm clearance:** `{s['arm_mm']}` mm  \n"
            f"**Opposite-base clearance:** "
            f"`{s['base_mm']}` mm  \n\n"
            f"**Last recording:** `{s['file'] or 'None'}`"
        )


def build_ui(control):
    with gr.Blocks(
        title="DASL Teleoperation Dashboard"
    ) as demo:

        gr.Markdown(
            "# DASL | Dual-Arm Teleoperation\n"
            "MuJoCo simulation · Two RB5 followers · "
            "No hardware commands"
        )

        sliders = []

        with gr.Row():
            for side in ("Left", "Right"):
                with gr.Column():
                    gr.Markdown(f"### {side} RB5")

                    for axis, limit in (
                        ("X", MAX_XY),
                        ("Y", MAX_XY),
                        ("Z", MAX_Z),
                    ):
                        slider = gr.Slider(
                            -limit,
                            limit,
                            value=0,
                            step=1,
                            label=f"{side} leader {axis} (mm)",
                        )
                        sliders.append(slider)

        with gr.Row():
            apply = gr.Button(
                "Apply Targets",
                variant="primary",
            )
            reset = gr.Button("Return to Start")

        with gr.Row():
            pause = gr.Button("Pause")
            resume = gr.Button("Resume")
            record = gr.Button("Start Recording")
            stop_record = gr.Button("Stop Recording")

        message = gr.Textbox(
            label="Command feedback",
            interactive=False,
        )

        telemetry = gr.Markdown(control.telemetry())

        apply.click(
            control.send_targets,
            inputs=sliders,
            outputs=message,
        )

        reset.click(
            control.reset,
            outputs=sliders + [message],
        )

        pause.click(
            lambda: control.command("pause"),
            outputs=message,
        )

        resume.click(
            lambda: control.command("resume"),
            outputs=message,
        )

        record.click(
            lambda: control.command("record"),
            outputs=message,
        )

        stop_record.click(
            lambda: control.command("stop_record"),
            outputs=message,
        )

        gr.Timer(0.5).tick(
            control.telemetry,
            outputs=telemetry,
        )

    return demo


def main():
    base = load_script(
        "19b_gradio_dual_teleop.py", "dasl19b"
    )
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

    base.configure_mounts(model)

    q0 = np.asarray(
        settings.ready_pose.joints_deg,
        dtype=float,
    )

    arms = {
        side: script08.SimulatedArm(
            side.upper(),
            scene.get_joint_indices(model, side + "_"),
            q0,
            settings,
        )
        for side in ("left", "right")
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

    control = Control()
    demo = build_ui(control)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        inbrowser=False,
        prevent_thread_lock=True,
        show_error=True,
    )

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    recording_file = None
    writer = None
    paused = False
    stopped = False
    frames = 0

    def close_recording():
        nonlocal recording_file, writer
        if recording_file is not None:
            recording_file.close()
            recording_file = None
            writer = None

    print("\n===== DASL SCRIPT 20 =====")
    print("Dashboard: http://127.0.0.1:7861")
    print("Recording directory:", output_dir)
    print("Hardware commands: NONE\n")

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
            control.update(mode="Ready")

            while viewer.is_running():
                tick = time.monotonic()

                while not control.commands.empty():
                    name, payload = (
                        control.commands.get_nowait()
                    )

                    if name == "pause":
                        paused = True
                        control.update(
                            paused=True,
                            mode="Paused" if not stopped
                            else "Stopped",
                        )

                    elif name == "resume":
                        if not stopped:
                            paused = False
                            control.update(
                                paused=False,
                                mode="Running",
                            )

                    elif name == "targets":
                        if not stopped:
                            # Queued targets may be changed while
                            # paused, but motion remains frozen.
                            leaders["left"].move_to(payload[:3])
                            leaders["right"].move_to(payload[3:])

                    elif name == "record":
                        if writer is None and not stopped:
                            stamp = datetime.now().strftime(
                                "%Y%m%d_%H%M%S_%f"
                            )
                            path = (
                                output_dir
                                / f"dual_teleop_{stamp}.csv"
                            )

                            recording_file = path.open(
                                "w", newline=""
                            )
                            writer = csv.writer(recording_file)

                            writer.writerow([
                                "time_s",
                                "left_x_mm",
                                "left_y_mm",
                                "left_z_mm",
                                "right_x_mm",
                                "right_y_mm",
                                "right_z_mm",
                                "arm_clearance_mm",
                                "base_clearance_mm",
                            ])

                            frames = 0
                            control.update(
                                recording=True,
                                frames=0,
                                file=str(path),
                            )

                    elif name == "stop_record":
                        close_recording()
                        control.update(recording=False)

                if not paused and not stopped:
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

                        contacts, arm_mm, base_mm = (
                            base.clearance(
                                model, data, script09
                            )
                        )

                        if (
                            contacts
                            or arm_mm < CLEARANCE_MM
                            or base_mm < CLEARANCE_MM
                        ):
                            raise RuntimeError(
                                "Clearance threshold exceeded: "
                                f"arm={arm_mm:.3f}, "
                                f"base={base_mm:.3f}"
                            )

                        positions = {}

                        for side, arm in arms.items():
                            tcp, _ = arm.robot.tcp(arm.q)
                            positions[side] = (
                                tcp - arm.start
                            ).round(3).tolist()

                        if writer is not None:
                            writer.writerow([
                                frames * DT,
                                *positions["left"],
                                *positions["right"],
                                arm_mm,
                                base_mm,
                            ])

                            frames += 1

                            if frames % 50 == 0:
                                recording_file.flush()

                        control.update(
                            mode="Running",
                            left=positions["left"],
                            right=positions["right"],
                            arm_mm=round(arm_mm, 3),
                            base_mm=round(base_mm, 3),
                            frames=frames,
                        )

                    except Exception as exc:
                        stopped = True
                        close_recording()

                        for side, arm in arms.items():
                            arm.q = previous_q[side]
                            arm.write_to_mujoco(data)

                        mj.mj_forward(model, data)

                        control.update(
                            mode=f"STOPPED: {exc}",
                            recording=False,
                        )
                        print("SIMULATION STOP:", exc)

                viewer.sync()

                remaining = DT - (
                    time.monotonic() - tick
                )

                if remaining > 0:
                    time.sleep(remaining)

    finally:
        close_recording()
        control.update(
            mode="Viewer closed",
            recording=False,
        )
        demo.close()

    print("Script 20 ended.")
    print("Hardware commands: NONE")


if __name__ == "__main__":
    main()
