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

import time
from collections import deque
from copy import deepcopy
from importlib import import_module
from queue import SimpleQueue

import mujoco as mj
import numpy as np

from dasl_arms_sim.core.soft_limits import MotionRejected, find_safe_step
from dasl_arms_sim.core.state import SimulationState
from dasl_arms_sim.interfaces.gradio import panel
from dasl_arms_sim.visualization.viewer import SimulationViewer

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

# Shared, thread-safe state for the simulation and dashboard.
state = SimulationState()


def toggle_markers(visible):
    """Update marker visibility without moving the robots."""
    state.set_markers(bool(visible))


def set_layers(*values):
    """Update visualization preferences from Gradio."""
    names = list(state.get_layers())
    state.set_layers(dict(zip(names, values)))


def read_details():
    """Return the selected live measurements."""
    return state.read_details()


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


# 4. INITIALIZE THE SIMULATION


class RejectedPose(ValueError):
    """A candidate pose that must not reach the followers."""


def check_joint_limits(model, data):
    """Report the first joint exceeding its MuJoCo limits."""
    ids = np.flatnonzero(model.jnt_limited.astype(bool))
    positions = data.qpos[model.jnt_qposadr[ids]]
    bounds = model.jnt_range[ids]

    bad = (
        ~np.isfinite(positions)
        | (positions < bounds[:, 0] - 1e-9)
        | (positions > bounds[:, 1] + 1e-9)
    )

    if not np.any(bad):
        return

    index = int(np.flatnonzero(bad)[0])
    joint_id = int(ids[index])

    name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint_id) or f"joint {joint_id}"

    angle = float(np.degrees(positions[index]))
    lower, upper = np.degrees(bounds[index])

    raise RejectedPose(
        f"Joint limit | {name}: requested {angle:+.2f}°; "
        f"allowed {lower:+.2f}° to {upper:+.2f}°"
    )


def get_leader_joint_limits(model, arms, home):
    """Read the model's joint limits for both virtual leaders.

    Returns:
        Array shaped (2, 7, 2), containing degree limits.
    """
    limits = []

    for arm in arms:
        joint_ids = np.asarray(arm.leader, dtype=int)

        if joint_ids.shape != (7,):
            raise ValueError(f"Expected 7 leader joints, got {joint_ids.shape}")

        if not np.all(model.jnt_limited[joint_ids]):
            raise ValueError("A leader joint has no finite model limit")

        joint_limits = np.degrees(model.jnt_range[joint_ids])

        if not np.isfinite(joint_limits).all():
            raise ValueError("Leader joint limits must be finite")

        if np.any(joint_limits[:, 0] >= joint_limits[:, 1]):
            raise ValueError("Invalid leader joint range")

        limits.append(joint_limits)

    limits = np.asarray(limits)

    if limits.shape != (2, 7, 2):
        raise ValueError(f"Unexpected limit shape: {limits.shape}")

    if np.any(home < limits[:, :, 0]) or np.any(home > limits[:, :, 1]):
        raise ValueError("A leader home position is outside model limits")

    return limits


def main():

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
    blocked = False

    shown.qpos[:] = trial.qpos

    mj.mj_forward(m, shown)

    # ========================================================
    # 6. START THE GRADIO SERVER
    # ========================================================

    # Identify the original MuJoCo endpoint sites.
    tips = [m.site(side + "_tip").id for side in scene.SIDES]

    # Preserve their original opacity.
    alpha = m.site_rgba[tips, 3].copy()

    joint_limits = get_leader_joint_limits(m, arms, home)

    print("\n=== LEADER JOINT LIMITS (DEGREES) ===")
    for side, values in zip(("Left", "Right"), joint_limits):
        print(f"{side}:")
        for name, (minimum, maximum) in zip(names, values):
            print(f"  {name}: {minimum:+.2f} to {maximum:+.2f}")

    app = panel(
        home=home,
        names=names,
        joint_limits=joint_limits,
        commands=state.commands,
        toggle_markers=toggle_markers,
        set_layers=set_layers,
        read_details=read_details,
        get_layers=state.get_layers,
        get_status=state.get_status,
    )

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

                for msg in state.drain_commands():
                    # A None message represents a reset.
                    if msg is None:
                        (
                            arms,
                            current,
                            target,
                            enabled,
                            stopped,
                        ) = restart()
                        blocked = False

                        with viewer.lock():
                            shown.qpos[:] = trial.qpos
                            mj.mj_forward(m, shown)

                    elif not stopped:
                        # First two values are clutch states.
                        enabled = list(msg[:2])
                        blocked = False

                        # Convert the remaining fourteen
                        # values into two seven-joint arrays.
                        target = np.array(
                            msg[2:],
                            dtype=float,
                        ).reshape(2, 7)

                # --------------------------------------------
                # Calculate the next candidate pose.
                # --------------------------------------------

                if not stopped and not blocked:
                    try:
                        # Move at most 20 degrees per second.
                        requested_step = np.clip(
                            target - current,
                            -20 * dt,
                            20 * dt,
                        )

                        # Save the accepted MuJoCo pose. Every
                        # candidate starts from this same pose.
                        accepted_qpos = shown.qpos.copy()

                        def evaluate(fraction):
                            """Evaluate motion without changing live state."""
                            candidate_arms = deepcopy(arms)
                            candidate_current = current + fraction * requested_step

                            trial.qpos[:] = accepted_qpos

                            # Fraction zero represents the already
                            # accepted configuration, not another
                            # planner step.
                            if fraction > 0.0:
                                for k, arm in enumerate(candidate_arms):
                                    arm.update(
                                        m,
                                        trial,
                                        np.deg2rad(candidate_current[k]),
                                        enabled[k],
                                    )

                            try:
                                check_joint_limits(m, trial)
                            except RejectedPose as error:
                                raise MotionRejected(str(error)) from error

                            mj.mj_forward(m, trial)

                            candidate_dist = (
                                np.array(
                                    [
                                        mj.mj_geomDistance(m, trial, a, b, 10.0, None)
                                        for a, b in pairs
                                    ],
                                    dtype=float,
                                )
                                * 1000
                            )

                            if not np.isfinite(candidate_dist).all():
                                raise ValueError("Non-finite clearance measurement")

                            if candidate_dist.min() < 50.0:
                                raise MotionRejected(
                                    f"RB5 clearance "
                                    f"{candidate_dist.min():.2f} mm; "
                                    "minimum 50.00 mm"
                                )

                            # Return an independent pose snapshot.
                            return (
                                candidate_arms,
                                candidate_current,
                                trial.qpos.copy(),
                                candidate_dist.copy(),
                            )

                        result = find_safe_step(
                            evaluate,
                            iterations=12,
                        )

                        limit_warning = result.warning

                        if result.fraction == 0.0 and result.limited:
                            raise RejectedPose(limit_warning or "No safe movement")

                        (
                            candidate_arms,
                            candidate_current,
                            candidate_qpos,
                            dist,
                        ) = result.candidate

                        # Restore the accepted candidate, not the
                        # last trial evaluated by binary search.
                        trial.qpos[:] = candidate_qpos
                        mj.mj_forward(m, trial)

                        if result.limited:
                            # Hold at the validated boundary until
                            # another operator command arrives.
                            blocked = True
                            target = candidate_current.copy()

                    except RejectedPose as error:
                        # Discard the candidate and wait for a new
                        # slider command. Both followers hold.
                        blocked = True
                        target = current.copy()

                        state.set_status(
                            f"REJECTED | {error} | Followers holding. Adjust slider."
                        )
                        print(state.get_status())

                    except (
                        ValueError,
                        RuntimeError,
                        np.linalg.LinAlgError,
                    ) as error:
                        # Hold the last accepted pose.
                        # Require a reset before continuing.
                        stopped = True

                        state.set_status(
                            f"Stopped | {error} | Reset simulation to continue."
                        )

                        print(state.get_status())

                    else:
                        # ------------------------------------
                        # Accept the validated configuration.
                        # ------------------------------------

                        # Commit only a fully validated pose.
                        arms = candidate_arms
                        current = candidate_current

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
                        state.set_status(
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

                        if limit_warning is not None:
                            state.set_status(
                                f"LIMIT | {limit_warning} | "
                                "At validated boundary. Adjust slider."
                            )
                            print(state.get_status())

                # Refresh the MuJoCo viewer.
                # Refresh visualization independently
                # of the robot controller.

                with viewer.lock():
                    visible = state.markers_visible()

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

                        state.set_details(
                            measure(
                                m,
                                shown,
                                arms,
                                pairs,
                                dist,
                                origin,
                                lowest,
                            )
                        )

                    # Joint labels can be toggled independently
                    # of endpoint markers and movement trails.

                # Build the selected numerical overlays.
                texts = []
                active_layers = state.get_layers()
                current_details = state.get_details()
                current_status = state.get_status()

                # Display joint names and live angles only
                # when requested through Gradio.
                if active_layers["Joint labels"]:
                    with viewer.lock():
                        texts.append(joint_legend(m, shown, arms))

                # Always show a stop message, regardless
                # of the display settings.
                if stopped:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                            current_status,
                            None,
                        )
                    )

                # Display the Cartesian translations
                # in the upper-right corner.
                if active_layers["Motion mapping"]:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_TOPRIGHT,
                            current_details[1],
                            None,
                        )
                    )

                # Display clearance and proximity
                # information in the upper-left corner.
                if active_layers["Clearance"]:
                    texts.append(
                        (
                            None,
                            mj.mjtGridPos.mjGRID_TOPLEFT,
                            current_details[2],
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
    try:
        main()
    except KeyboardInterrupt:
        print("Simulation interrupted by user.")
