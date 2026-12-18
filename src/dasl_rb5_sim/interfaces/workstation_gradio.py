"""Interactive virtual RB-Y1 controls for DASL-RB5-Sim.

Gradio collects operator commands.
The simulation engine owns all robot motion and validation.
"""

import time
from threading import Lock

import gradio as gr
import numpy as np

from dasl_rb5_sim.core.state import SimulationState


JOINT_NAMES = (
    "Shoulder Pitch",
    "Shoulder Roll",
    "Shoulder Yaw",
    "Elbow",
    "Wrist Yaw 1",
    "Wrist Pitch",
    "Wrist Yaw 2",
)


class GradioInterface:
    """Provide browser-based virtual leader controls."""

    def __init__(self, sim):
        self.sim = sim
        self.state = SimulationState()

        self.lock = Lock()
        self.refresh = None
        self.status = "Ready"

        # Store commands in radians internally.
        self.target = sim.observe()["leader_positions"].copy()

        self.clutches = list(sim.enabled)
        self.hold = False

        # Read the actual leader joint limits from MuJoCo.
        ids = np.array([
            arm.leader for arm in sim.arms
        ])

        self.limits = sim.model.jnt_range[ids].copy()

        if not sim.model.jnt_limited[ids].all():
            raise ValueError("Expected 14 limited leader joints.")

    def publish(self, status, restore=False):
        """Publish simulation feedback to the browser."""

        with self.lock:
            self.status = status

            if restore or self.refresh is not None:
                angles = (
                    np.degrees(self.target)
                    .round(6)
                    .ravel()
                    .tolist()
                )

                self.refresh = self.clutches + angles

    def poll(self):
        """Refresh status and restore controls when required."""

        with self.lock:
            fields = self.refresh
            self.refresh = None

            return [self.status] + (
                fields or [gr.skip()] * 16
            )

    def _resume_step(self):
        """Start a fresh controller reference at the accepted pose."""

        from copy import copy

        sim = self.sim

        # Preserve the previously validated controllers.
        previous = sim.arms

        # Create a temporary backend without changing the
        # configured home positions used by reset().
        backend = copy(sim.backend)

        backend.ready_poses = np.stack([
            arm.q for arm in previous
        ])

        # Initialize new planners using the current follower
        # positions instead of the original ready pose.
        fresh = backend.create_channels(
            sim.model,
            sim.chains,
            sim.scene.SIDES,
        )

        angles = sim.observe()["leader_positions"]

        # Establish clutch references at the held position.
        # No follower motion is applied during this process.
        for arm, q, engaged in zip(
            fresh,
            angles,
            sim.enabled,
        ):
            for pressed in (False, engaged, engaged):
                arm.hand.update(
                    q,
                    backend._leader.handle(pressed, 500),
                )

        # Validate the recovery through the existing engine.
        sim.arms = fresh

        try:
            return sim.step(
                self.target,
                clutches=tuple(self.clutches),
            )

        finally:
            # The engine replaces sim.arms when a candidate
            # is accepted. Otherwise restore the old controllers.
            if sim.arms is fresh:
                sim.arms = previous

    def tick(self):
        """Process one simulation control interval."""

        # Preserve hold information until the next command.
        recovering = self.hold

        # Only the simulation thread accesses MuJoCo.
        for kind, i, value in self.state.drain_commands():

            if kind == "reset":
                recovering = False
                self.sim.reset()

                self.target = (
                    self.sim.observe()["leader_positions"].copy()
                )

                self.clutches = list(self.sim.enabled)

                self.publish("Reset", restore=True)

            elif kind == "clutch":
                self.clutches[i] = bool(value)

            elif kind == "joint":
                k, j = divmod(i, 7)

                lower, upper = self.limits[k, j]

                # Respect exact model limits despite browser
                # rounding of nominal degree values.
                self.target[k, j] = np.clip(
                    np.deg2rad(value),
                    lower,
                    upper,
                )

            self.hold = False

        # Continue rendering while awaiting a corrected command.
        if self.hold:
            self.sim.render()
            return

        if recovering:
            result = self._resume_step()

            if result["accepted"]:
                print("RECOVERED | Controller reference restored.")

        else:
            result = self.sim.step(
                self.target,
                clutches=tuple(self.clutches),
            )

        obs = result["observation"]

        if not result["accepted"]:

            # Discard outstanding targets following rejection.
            # Restore the last accepted leader configuration.
            self.target = obs["leader_positions"].copy()

            self.clutches = list(self.sim.enabled)
            self.hold = True

            message = (
                "HELD | "
                + result["reason"]
                + " | Move away from the limit to resume."
            )

            self.publish(message, restore=True)

            print(message)
            return

        self.publish(
            f"RUNNING | {obs['time']:.2f} s | "
            f"Inter-arm clearance: "
            f"{result['minimum_clearance'] * 1000:.1f} mm"
        )

    def joint_callback(self, index):
        """Create a callback for one independent joint."""

        def submit(value):
            self.state.send_command(
                ("joint", index, float(value))
            )

        return submit

    def clutch_callback(self, index):
        """Create a callback for one clutch."""

        def submit(value):
            self.state.send_command(
                ("clutch", index, bool(value))
            )

        return submit

    def reset_callback(self):
        """Request a complete simulation reset."""

        self.state.send_command(("reset", 0, None))

    def build(self):
        """Construct the browser dashboard."""

        home = np.degrees(self.target)
        limits = np.degrees(self.limits)

        with gr.Blocks(title="DASL RB5 Simulator") as app:

            gr.Markdown(
                "# DASL · RB5 Simulation Workstation\n"
                "Virtual RB-Y1 leader controls  |  Simulation only"
            )

            status = gr.Textbox(
                label="Simulation status",
                value="Initializing simulation...",
                interactive=False,
                lines=2,
            )

            switches = []
            sliders = []

            with gr.Row():

                for k, title in enumerate(
                    (
                        "Left Leader · Orange",
                        "Right Leader · Blue",
                    )
                ):

                    with gr.Column():

                        gr.Markdown(f"### {title}")

                        clutch = gr.Checkbox(
                            label="Clutch engaged",
                            value=self.clutches[k],
                        )

                        switches.append(clutch)

                        clutch.input(
                            self.clutch_callback(k),
                            inputs=clutch,
                            queue=False,
                        )

                        for j, name in enumerate(JOINT_NAMES):

                            lower, upper = limits[k, j]

                            # Round browser bounds outward to avoid
                            # rejecting nominal endpoint values.
                            minimum = float(
                                np.floor(lower * 100) / 100
                            )

                            maximum = float(
                                np.ceil(upper * 100) / 100
                            )

                            joint_number = j + 7 if k == 0 else j

                            slider = gr.Slider(
                                minimum=minimum,
                                maximum=maximum,
                                value=float(home[k, j]),
                                step=0.1,
                                label=f"J{joint_number} · {name} (°)",
                            )

                            sliders.append(slider)

                            # Submit only the changed joint.
                            # This prevents stale slider values from
                            # resubmitting a previously rejected pose.
                            slider.release(
                                self.joint_callback(k * 7 + j),
                                inputs=slider,
                                queue=False,
                            )

            with gr.Row():

                reset = gr.Button(
                    "Reset simulation",
                    variant="primary",
                )

                reset.click(
                    self.reset_callback,
                    queue=False,
                )

            gr.Markdown(
                "Release a slider to move its leader. "
                "Disengage a clutch to reposition a leader "
                "independently of its follower.\n\n"
                "**MuJoCo:** Press V to switch cameras."
            )

            # Refresh browser feedback independently of the
            # simulation control frequency.
            gr.Timer(0.20).tick(
                self.poll,
                outputs=[status] + switches + sliders,
                queue=False,
            )

        return app

    def run(self):
        """Launch Gradio and maintain the simulation control loop."""

        app = self.build()

        print("\n===== DASL RB5 WORKSTATION =====")
        print("Input: Virtual RB-Y1 leaders")
        print("Backend:", type(self.sim.backend).__name__)
        print("Control frequency:", 1 / self.sim.dt, "Hz")
        print("Hardware commands: NONE")

        monitor = self.sim.workstation_monitor

        if monitor is not None:
            print("Workstation monitoring: ENABLED")
            print("Workstation pairs:", len(monitor.pairs))
            print("Workstation threshold:", monitor.limit * 1000, "mm")

        print("Press V in MuJoCo to toggle cameras.")
        print("Close MuJoCo to exit.")
        print("================================\n")

        try:
            app.launch(
                server_name="127.0.0.1",
                share=False,
                prevent_thread_lock=True,
            )

            while self.sim.is_running():
                start = time.monotonic()

                self.tick()

                elapsed = time.monotonic() - start

                time.sleep(
                    max(0.0, self.sim.dt - elapsed)
                )

        finally:
            app.close()
            print("Gradio interface closed.")


class DiagnosticInterface(GradioInterface):
    """Extend Gradio with live workspace restriction feedback."""

    def __init__(self, sim, diagnostics):
        super().__init__(sim)

        self.diagnostics = diagnostics

    def tick(self):
        """Execute the normal simulation and inspect the result."""

        super().tick()

        # Preserve collision and joint-limit rejection messages.
        if self.hold:
            return

        messages = self.diagnostics.inspect()

        with self.lock:
            self.status = (
                self.status
                + "\n"
                + "\n".join(messages)
            )
