"""DASL Script 28 — Interactive virtual leader controller.

Author: Timothy Zinwota

Purpose:
    Control two virtual RB-Y1 leader arms using a Gradio
    interface and observe the corresponding RB5 movements.

Dependencies:
    Script 21 — Virtual leader implementation.
    Script 25 — Independent follower control channels.
    Script 27 — Aligned four-arm environment.

Simulation only.
No physical robot connections or hardware commands.
"""

from collections import deque
from importlib import import_module
from queue import SimpleQueue
import time

import gradio as gr
import mujoco as mj
from dasl_sim.visualization.viewer import SimulationViewer
import numpy as np


# 1. REUSE OUR EXISTING ROBOTICS IMPLEMENTATION


# Script 27 provides the aligned simulation environment.
scene = import_module("27_aligned")

# Script 25 provides independent leader-follower channels.
control = import_module("25_four_arms")


# 2. INITIAL LEADER ARM CONFIGURATIONS


# Each row represents one seven-joint RB-Y1 leader arm.
# All values here are expressed in degrees.
#
# The starting pose matches Script 27.
# Both elbows begin bent at 45 degrees.

home = np.array(
    [
        [0, 35, 0, -45, 0, 0, 0],
        [0, -35, 0, -45, 0, 0, 0],
    ],
    dtype=float,
)

# Human-readable joint names for the browser interface.
names = [
    "Shoulder pitch",
    "Shoulder roll",
    "Shoulder yaw",
    "Elbow",
    "Wrist yaw 1",
    "Wrist pitch",
    "Wrist yaw 2",
]

# Gradio and MuJoCo run in different execution contexts.
# This queue lets Gradio submit requests without directly
# modifying the robot model or simulation data.
commands = SimpleQueue()

status = "Starting MuJoCo..."


# 3. CREATE THE GRADIO CONTROL PANEL


from threading import Event


# Start with markers visible.
show_markers = Event()
show_markers.set()


def toggle_markers(visible):
    """Change marker visibility without moving the robots."""

    if visible:
        show_markers.set()
    else:
        show_markers.clear()


# Display settings are independent of the robot controller.
# Turning off a visualization must never disable monitoring.

layers = {
    "Joint labels": True,
    "Motion mapping": True,
    "Clearance": True,
}

details = ("", "", "")


def set_layers(*values):
    """Update the visualization preferences from Gradio."""

    global layers

    layers = dict(zip(layers, values))


def read_details():
    """Return only the measurements selected by the user."""

    return "\n\n".join(
        text
        for text, enabled in zip(
            details,
            layers.values(),
        )
        if enabled
    )


# ============================================================
# Draw leader joint labels in the MuJoCo viewer.
# ============================================================


def joint_legend(model, data, arms):
    """Display live joint angles for all four arms.

    The information is displayed in a fixed corner
    of the MuJoCo viewer.

    No lines or labels are drawn on the robots.
    """

    def values(group, index):
        """Read the left and right joint angles in degrees."""

        # Find the corresponding joint IDs for both arms.
        ids = [getattr(arm, group)[index] for arm in arms]

        # MuJoCo stores hinge angles in radians.
        # Convert them to degrees for easier interpretation.
        left, right = np.degrees(data.qpos[model.jnt_qposadr[ids]])

        return f"{left:+.1f} / {right:+.1f}"

    # --------------------------------------------------------
    # RB-Y1 leader joint information.
    #
    # The original URDF uses J7 through J13 on the left
    # and J0 through J6 on the right.
    # --------------------------------------------------------

    leaders = ["RB-Y1    L / R (deg)"]

    for i, name in enumerate(names):
        leaders.append(f"J{i + 7}/J{i} {name}  " + values("leader", i))

    # --------------------------------------------------------
    # RB5 follower joint information.
    #
    # Each RB5 contains six independently driven joints.
    # These angles are calculated through the existing
    # Cartesian mapping and follower controller.
    # --------------------------------------------------------

    follower_names = (
        "Base",
        "Shoulder",
        "Elbow",
        "Wrist 1",
        "Wrist 2",
        "Wrist 3",
    )

    followers = ["RB5    L / R (deg)"]

    for i, name in enumerate(follower_names):
        followers.append(f"J{i + 1} {name}  " + values("follower", i))

    # MuJoCo supports two columns of overlay text.
    # Keep the information away from the robot geometry.
    return (
        None,
        mj.mjtGridPos.mjGRID_BOTTOMRIGHT,
        "\n".join(leaders),
        "\n".join(followers),
    )


# ============================================================
# Calculate live kinematic and collision measurements.
# ============================================================


def measure(m, d, arms, pairs, dist, origin, lowest):
    """Report measurements from the accepted robot pose."""

    def name(geom_id):
        """Return a readable geometry or body name."""

        return m.geom(geom_id).name or m.body(int(m.geom_bodyid[geom_id])).name

    def angles(ids):
        """Read actual simulated joint angles in degrees."""

        q = np.degrees(d.qpos[m.jnt_qposadr[ids]])

        return " ".join(f"{value:+.1f}" for value in q)

    def xyz(delta):
        """Express movement from the operator's perspective.

        Forward corresponds to negative world Y.
        Left corresponds to positive world X.
        Up corresponds to positive world Z.
        """

        values = (
            -delta[1],
            delta[0],
            delta[2],
        )

        return " ".join(f"{value:+.1f}" for value in values)

    joints = ["Joint angles (deg)"]

    motion = ["From reset (mm)    Forward / Left / Up"]

    for k, arm in enumerate(arms):
        side = ("L", "R")[k]

        # Display all seven leader joint angles.
        joints.append(
            f"{side} leader J{7 if not k else 0} onward   {angles(arm.leader)}"
        )

        # Display all six follower joint angles.
        joints.append(f"{side} RB5 J1-6   {angles(arm.follower)}")

        # Read the leader wrist position and
        # corresponding follower flange position.
        hand = d.body(arm.wrist).xpos * 1000

        tip = d.site(arm.side + "_tip").xpos * 1000

        # Convert the mapped target from the individual
        # RB5 base frame into world coordinates.
        mount = d.body(arm.side + "_link1").xpos.copy()

        # Both mounting surfaces are at world Z = 0.
        mount[2] = 0

        # Measure the distance between the requested
        # follower target and its simulated position.
        error = np.linalg.norm(arm.hand.target + mount * 1000 - tip)

        clutch = "ON" if arm.hand.clutch.engaged else "OFF"

        motion.append(f"{side} hand   {xyz(hand - origin[k])}   clutch {clutch}")

        motion.append(f"{side} RB5    {xyz(tip - origin[k + 2])}   error {error:.2f}")

    # Count contacts between monitored robot geometries.
    # Ignore the previously identified own-base overlap.
    monitored = {tuple(sorted(pair)) for pair in pairs}

    contacts = sum(
        tuple(sorted((contact.geom1, contact.geom2))) in monitored
        for contact in d.contact
    )

    # Identify the closest monitored geometry pair.
    a, b = pairs[int(dist.argmin())]

    clearance = [
        f"Arm {dist[:36].min():.1f} mm    Base {dist[36:].min():.1f} mm",
        f"Nearest   {name(a)} / {name(b)}",
        f"Margin above 50 mm   {dist.min() - 50:.1f} mm",
        f"Min since reset {lowest:.1f} mm    Contacts {contacts}",
    ]

    return tuple(
        "\n".join(rows)
        for rows in (
            joints,
            motion,
            clearance,
        )
    )


def panel():
    """Build the browser interface for both virtual leaders."""

    def send(*values):
        """Submit the latest slider and clutch settings."""

        commands.put(values)

    def reset():
        """Return the simulation and sliders to their start."""

        commands.put(None)

        return [
            True,
            True,
            *home.flatten().tolist(),
        ]

    with gr.Blocks(title="DASL | Dual leaders") as app:
        gr.Markdown(
            "# DASL · Virtual RB-Y1 leaders\n"
            "Release a slider to move. Angles in degrees."
        )

        switches = []
        sliders = []

        # Place both control panels side by side so that
        # the layout matches the MuJoCo environment.
        with gr.Row():
            for k, title in enumerate(
                [
                    "Left leader · Orange",
                    "Right leader · Blue",
                ]
            ):
                with gr.Column():
                    gr.Markdown("### " + title)

                    # Each leader has its own clutch.
                    # Releasing a clutch allows its leader
                    # to move while the follower holds target.
                    switches.append(
                        gr.Checkbox(
                            value=True,
                            label="Clutch engaged",
                        )
                    )

                    for j, label in enumerate(names):
                        # Experimental slider ranges around
                        # the initial virtual leader pose.
                        #
                        # These ranges can be adjusted later.
                        radius = [15, 25, 20, 40, 30, 30, 30][j]

                        center = float(home[k, j])

                        sliders.append(
                            gr.Slider(
                                minimum=center - radius,
                                maximum=center + radius,
                                value=center,
                                step=1,
                                label=label,
                            )
                        )

        # Keep the input order consistent.
        #
        # First two values are clutch states.
        # Remaining fourteen values are joint angles.
        # Visualization controls.
        markers = gr.Checkbox(
            value=True,
            label="Show endpoint markers and trails",
        )

        markers.input(
            toggle_markers,
            inputs=markers,
            queue=False,
        )

        # Display the original RB-Y1 joint identifiers
        # beside their corresponding sliders.
        for i, slider in enumerate(sliders):
            slider.label = f"J{(i + 7) % 14}  {names[i % 7]}"

        with gr.Row():
            checks = [
                gr.Checkbox(
                    label=key,
                    value=True,
                )
                for key in layers
            ]

        for check in checks:
            check.input(
                set_layers,
                inputs=checks,
                queue=False,
            )

        gr.Markdown(
            "Each hand drives its own RB5 through "
            "wrist position. The last three wrist "
            "axes rotate around that point."
        )

        # Display all 26 joint angles and the
        # selected simulation measurements.
        diagnostics = gr.Textbox(
            label="Live measurements",
            lines=14,
            interactive=False,
        )

        gr.Timer(0.25).tick(
            read_details,
            outputs=diagnostics,
            queue=False,
        )

        fields = switches + sliders

        # Send a movement request when the operator
        # releases a slider.
        for widget in sliders:
            widget.release(
                send,
                inputs=fields,
                queue=False,
            )

        # Clutch changes are transmitted immediately.
        for switch in switches:
            switch.input(
                send,
                inputs=fields,
                queue=False,
            )

        gr.Button("Reset simulation").click(
            reset,
            outputs=fields,
            queue=False,
        )

        # Display the latest simulation information.
        info = gr.Textbox(
            label="Simulation status",
            interactive=False,
            lines=4,
        )

        # Refresh the displayed measurements four
        # times per second.
        gr.Timer(0.25).tick(
            lambda: (
                status
                if layers["Clearance"] or "Stopped" in status
                else status.splitlines()[0]
            ),
            outputs=info,
            queue=False,
        )

    return app


# 4. INITIALIZE THE SIMULATION


def main():

    global status

    # Load Taeuk's existing simulation settings.
    cfg, _ = scene.v.load_settings(scene.v.REPO / "configs/sim.yaml")

    # Preserve the aligned coordinate mapping
    # developed and tested in Script 27.
    cfg.mapping.lock_azimuth = False
    cfg.mapping.frame_yaw_deg = -90.0
    cfg.mapping.scale = 1.0

    # Use the controller's configured time step.
    dt = cfg.servo.period_s

    # Create the four-arm environment.
    m, chains, pairs = scene.make_scene()

    # Use separate simulation data for candidate
    # configurations and accepted configurations.
    #
    # A rejected candidate should never become the
    # pose displayed in the viewer.
    trial = mj.MjData(m)

    shown = mj.MjData(m)

    # Remember recent endpoint positions so we
    # can draw movement trails.
    trail = deque(maxlen=110)

    # ========================================================
    # 5. CREATE OR RESET BOTH CONTROL CHANNELS
    # ========================================================

    global details

    # Store the reference positions for displacement.
    origin = None

    # Track the smallest accepted clearance since reset.
    lowest = float("inf")

    def restart():
        """Initialize both arms at their starting poses."""

        arms = [
            control.Channel(
                m,
                cfg,
                side,
                chains[side],
            )
            for side in scene.SIDES
        ]

        # Taeuk's clutch implementation requires an
        # initial release followed by two pressed reads.
        for pressed in (False, True, True):
            for arm, q in zip(arms, home):
                arm.update(
                    m,
                    trial,
                    np.deg2rad(q),
                    pressed,
                )

        nonlocal origin, lowest

        origin = None

        lowest = float("inf")

        trail.clear()

        return (
            arms,
            home.copy(),
            home.copy(),
            [True, True],
            False,
        )

    arms, current, target, enabled, stopped = restart()

    shown.qpos[:] = trial.qpos

    mj.mj_forward(m, shown)

    # ========================================================
    # 6. START THE GRADIO SERVER
    # ========================================================

    # Identify the original MuJoCo endpoint sites.
    tips = [m.site(side + "_tip").id for side in scene.SIDES]

    # Preserve their original opacity.
    alpha = m.site_rgba[tips, 3].copy()

    app = panel()

    print("\n===== DASL SCRIPT 28c =====")
    print("Virtual RB-Y1 leaders: 2")
    print("RB5 followers: 2")
    print("Total joints:", m.njnt)
    print("Mounting separation: 1000 mm")
    print("Hardware commands: NONE")
    print("==========================\n")

    # Keep the browser interface local to this computer.
    # MuJoCo continues running in the main simulation loop.
    app.launch(
        server_name="127.0.0.1",
        share=False,
        prevent_thread_lock=True,
    )

    # ========================================================
    # 7. MAIN MUJOCO CONTROL LOOP
    # ========================================================

    try:
        # Camera presets from Script 27.
        def default_camera(cam):
            scene.camera(cam, top=False)

        def overhead_camera(cam):
            scene.camera(cam, top=True)

        with SimulationViewer(
            m,
            shown,
            camera_callback=default_camera,
            top_camera_callback=overhead_camera,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:

            while viewer.is_running():
                start = time.monotonic()

                # --------------------------------------------
                # Read the latest Gradio commands.
                # --------------------------------------------

                while not commands.empty():
                    msg = commands.get()

                    # A None message represents a reset.
                    if msg is None:
                        (
                            arms,
                            current,
                            target,
                            enabled,
                            stopped,
                        ) = restart()

                    elif not stopped:
                        # First two values are clutch states.
                        enabled = list(msg[:2])

                        # Convert the remaining fourteen
                        # values into two seven-joint arrays.
                        target = np.array(
                            msg[2:],
                            dtype=float,
                        ).reshape(2, 7)

                # --------------------------------------------
                # Calculate the next candidate pose.
                # --------------------------------------------

                if not stopped:
                    try:
                        # Gradually approach the requested
                        # slider angles at a maximum of
                        # 20 degrees per second per joint.
                        #
                        # This prevents immediate jumps when
                        # a slider is moved a large distance.
                        current += np.clip(
                            target - current,
                            -20 * dt,
                            20 * dt,
                        )

                        # Update the two leaders independently.
                        for k, arm in enumerate(arms):
                            arm.update(
                                m,
                                trial,
                                np.deg2rad(current[k]),
                                enabled[k],
                            )

                        # ------------------------------------
                        # Check all simulated joint limits.
                        # ------------------------------------

                        q = trial.qpos[m.jnt_qposadr]

                        outside = (q < m.jnt_range[:, 0]) | (q > m.jnt_range[:, 1])

                        if not np.isfinite(q).all() or np.any(
                            outside & m.jnt_limited.astype(bool)
                        ):
                            raise ValueError("Joint range exceeded.")

                        # Update all body and site positions.
                        mj.mj_forward(m, trial)

                        # ------------------------------------
                        # Check RB5 inter-arm clearance.
                        # ------------------------------------

                        dist = (
                            np.array(
                                [
                                    mj.mj_geomDistance(
                                        m,
                                        trial,
                                        a,
                                        b,
                                        10.0,
                                        None,
                                    )
                                    for a, b in pairs
                                ]
                            )
                            * 1000
                        )

                        # Stop the simulation if any monitored
                        # pair violates the clearance threshold.
                        if not np.isfinite(dist).all() or dist.min() < 50.0:
                            raise ValueError("RB5 clearance below 50 mm.")

                    except (
                        ValueError,
                        RuntimeError,
                        np.linalg.LinAlgError,
                    ) as error:
                        # Hold the last accepted pose.
                        # Require a reset before continuing.
                        stopped = True

                        status = f"Stopped | {error} | Reset simulation to continue."

                        print(status)

                    else:
                        # ------------------------------------
                        # Accept the validated configuration.
                        # ------------------------------------

                        # Record the leader wrist positions
                        # and the corresponding RB5 endpoints.
                        trail.append(
                            np.array(
                                [
                                    trial.body("Link_6L").xpos,
                                    trial.body("Link_6R").xpos,
                                    trial.site("left_tip").xpos,
                                    trial.site("right_tip").xpos,
                                ]
                            )
                            * 1000
                        )

                        with viewer.lock():
                            shown.qpos[:] = trial.qpos

                            shown.time += dt

                            mj.mj_forward(m, shown)

                            # Remove the previous annotations.
                            viewer.user_scn.ngeom = 0

                            # Reuse Script 27's labels,
                            # endpoint markers and trails.

                        # Send the latest simulation state
                        # back to the Gradio interface.
                        status = (
                            f"Left clutch: "
                            f"{arms[0].hand.clutch.engaged}    "
                            f"Right clutch: "
                            f"{arms[1].hand.clutch.engaged}\n"
                            f"Arm clearance: "
                            f"{dist[:36].min():.1f} mm\n"
                            f"Opposite-base clearance: "
                            f"{dist[36:].min():.1f} mm\n"
                            "Simulation only | "
                            "No hardware commands"
                        )

                # Refresh the MuJoCo viewer.
                # Refresh visualization independently
                # of the robot controller.

                with viewer.lock():
                    visible = show_markers.is_set()

                    # Show or hide the original flange sites.
                    m.site_rgba[tips, 3] = alpha if visible else 0.0

                    overlay = viewer.user_scn

                    # Clear annotations from the previous frame.
                    overlay.ngeom = 0

                    if trail:
                        scene.annotate(
                            overlay,
                            np.array(trail),
                            len(trail) - 1,
                        )

                        if not visible:
                            # Keep the four robot labels while
                            # hiding spheres and motion trails.
                            overlay.ngeom = 4

                    # Calculate metrics only after accepting
                    # a valid simulation configuration.
                    if trail and not stopped:
                        if origin is None:
                            origin = trail[-1].copy()

                        lowest = min(
                            lowest,
                            float(dist.min()),
                        )

                        details = measure(
                            m,
                            shown,
                            arms,
                            pairs,
                            dist,
                            origin,
                            lowest,
                        )

                    # Joint labels can be toggled independently
                    # of endpoint markers and movement trails.

                # Build the selected numerical overlays.
                texts = []
                # Display joint names and live angles only
                # when requested through Gradio.
                if layers["Joint labels"]:
                    with viewer.lock():
                        texts.append(joint_legend(m, shown, arms))

                # Always show a stop message, regardless
                # of the display settings.
                if stopped:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                            status,
                            None,
                        )
                    )

                # Display the Cartesian translations
                # in the upper-right corner.
                if layers["Motion mapping"]:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_TOPRIGHT,
                            details[1],
                            None,
                        )
                    )

                # Display clearance and proximity
                # information in the upper-left corner.
                if layers["Clearance"]:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_TOPLEFT,
                            details[2],
                            None,
                        )
                    )

                if texts:
                    viewer.set_texts(texts)

                else:
                    viewer.clear_texts()

                viewer.sync()

                # Maintain the configured control period
                # whenever the computation finishes in time.
                time.sleep(
                    max(
                        0.0,
                        dt - (time.monotonic() - start),
                    )
                )

    finally:
        # Shut down the local Gradio server when the
        # MuJoCo viewer closes.
        app.close()

        print("Simulation closed.")


if __name__ == "__main__":
    main()
