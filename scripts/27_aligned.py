"""DASL Script 27 — Aligned dual-arm teleoperation.

Author: Timothy Zinwota

Purpose:
    Visualize the relationship between two virtual
    RB-Y1 leaders and two simulated RB5 followers.

    Both stations face the same direction to make
    Cartesian translations easier to understand.

Dependencies:
    Script 21 — Independent virtual leader inputs.
    Script 25 — Four-arm scene and control channels.
    Taeuk's original teleoperation implementation.

All calculations are performed offline.
No commands are sent to physical hardware.
"""

import argparse
import csv
from importlib import import_module
from pathlib import Path

# Reuse our existing follower control implementation.
original = import_module("25_four_arms")
import time
import xml.etree.ElementTree as ET
from queue import SimpleQueue

import mujoco as mj
import numpy as np
from rb5_model import MODEL_PATH

v = import_module("21_virtual_leader")
from teleop.follow import TargetFollower
from teleop.kinematics import zyx_from_rot

SIDES = ("left", "right")
FLAT_X = {"left": 0.5, "right": -0.5}
BASE = np.array([0.0, 1.14, 0.59])
TURN = np.array([[0.0, 1, 0], [-1.0, 0, 0], [0, 0, 1]])
INK = ".09 .15 .22 1"
GOLD = "1 .54 .07 1"
BLUE = ".14 .41 .98 1"
JOINTS = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")


def visual(parent, shape, size, color, **kwargs):
    """Schematic leader parts never participate in RB5 proximity checks."""
    ET.SubElement(
        parent,
        "geom",
        type=shape,
        size=size,
        rgba=color,
        contype="0",
        conaffinity="0",
        **kwargs,
    )


def make_scene(*, rig=None):
    xml = ET.fromstring("""
    <mujoco model="DASL | Virtual leaders and RB5 followers">
      <compiler angle="radian"/>
      <visual><global offwidth="1280" offheight="720"/>
        <quality offsamples="2" shadowsize="1024"/></visual>
      <asset>
        <texture name="tiles" type="2d" builtin="checker" width="256" height="256"
                 rgb1=".55 .63 .69" rgb2=".69 .75 .8"/>
        <material name="mat" texture="tiles" texrepeat="2 2" texuniform="true"/>
      </asset>
      <worldbody>
        <geom type="plane" pos="0 0 -.002" size="0 0 .05"
              material="mat" contype="0" conaffinity="0"/>
        <light pos="1 -1 3" dir="-.3 .3 -1" diffuse=".35 .35 .35"/>
      </worldbody>
    </mujoco>""")
    world = xml.find("worldbody")

    # The arrows point away from the operator.
    # Orange represents the left-hand control channel.
    # Blue represents the right-hand control channel.
    # These guides have no collision geometry.

    for x, color in ((0.5, GOLD), (-0.5, BLUE)):
        for dx, y in (
            (0, 0.85),
            (-0.05, 0.32),
            (0.05, 0.32),
        ):
            visual(
                world,
                "capsule",
                ".005",
                color,
                fromto=f"{x} .24 .004 {x + dx} {y} .004",
            )

    stand = ET.SubElement(
        world, "body", name="leader", pos=" ".join(map(str, BASE)), quat="1 0 0 -1"
    )
    visual(stand, "box", ".1 .17 .014", INK, pos="0 0 -.576")
    visual(stand, "cylinder", ".025 .29", INK, pos="0 0 -.29")
    visual(stand, "capsule", ".025", INK, fromto="0 -.15 0 0 .15 0")
    # Follow actual parent/child links instead of assuming a mirror transform.
    urdf = ET.parse(v.URDF)
    chains = {}
    for side, suffix, color in zip(SIDES, ("L", "R"), (GOLD, BLUE)):
        body, parent, names = stand, "Base", []
        for i in range(7):
            link = f"Link_{i}{suffix}"
            (j,) = [
                j for j in urdf.findall("joint") if j.find("child").get("link") == link
            ]
            origin = j.find("origin")
            if j.find("parent").get("link") != parent or any(
                map(float, origin.get("rpy", "0 0 0").split())
            ):
                raise ValueError("Unsupported leader URDF chain")
            xyz = origin.get("xyz")
            if i and any(map(float, xyz.split())):
                visual(body, "capsule", ".018", color, fromto="0 0 0 " + xyz)
            body = ET.SubElement(body, "body", name=link, pos=xyz)
            # Small display-only inertia keeps co-located hinge bodies compilable.
            ET.SubElement(
                body,
                "inertial",
                mass=".05",
                pos="0 0 0",
                diaginertia=".0001 .0001 .0001",
            )
            lim = j.find("limit")
            names.append(j.get("name"))
            ET.SubElement(
                body,
                "joint",
                name=names[-1],
                axis=j.find("axis").get("xyz"),
                limited="true",
                range=lim.get("lower") + " " + lim.get("upper"),
            )
            if i in (2, 3, 6):
                visual(body, "sphere", ".03", INK)
            parent = link
        visual(body, "capsule", ".015", color, fromto="0 0 0 0 0 -.085")
        chains[side] = names

    if rig is not None:
        rig.build(world)

    spec = mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    children = []
    for side in SIDES:
        x = FLAT_X[side]
        child = mj.MjSpec.from_file(str(MODEL_PATH))
        children.append(child)
        child.worldbody.geoms[0].name = "mount"
        child.body("link6").add_site(
            name="tip",
            pos=[0, -0.0967, 0],
            size=[0.009, 0, 0],
            rgba=[1, 0.54, 0.07, 1] if side == "left" else [0.14, 0.41, 0.98, 1],
        )
        spec.attach(
            child,
            prefix=side + "_",
            suffix="",
            frame=(
                spec.worldbody.add_frame(pos=[x, 0, 0])
                if rig is None else rig.frame(spec, side)
            ),
        )
    m = spec.compile()
    if m.nq != 26 or m.njnt != 26:
        raise ValueError("Expected 14 leader and 12 follower joints")
    m.vis.headlight.ambient[:] = 0.47
    m.vis.headlight.diffuse[:] = 0.54
    groups = []
    for side in SIDES:
        group = [m.geom(side + "_mount").id]
        for i in range(1, 7):
            (g,) = np.flatnonzero(m.geom_bodyid == m.body(f"{side}_link{i}").id)
            group.append(int(g))
        for i, g in enumerate(group):
            m.geom_rgba[g, :3] = (
                [0.18, 0.66, 0.74] if i in (0, 1, 4, 6) else [0.84, 0.89, 0.94]
            )
        groups.append(group)
    left, right = groups
    pairs = [(a, b) for a in left[1:] for b in right[1:]]
    pairs += [(a, right[0]) for a in left[1:]] + [(left[0], b) for b in right[1:]]
    return m, chains, pairs


# ============================================================
# TRAJECTORY CONFIGURATION
# ============================================================

OUT = Path(__file__).resolve().parents[1] / "outputs"

# Each row represents one keyframe.
#
# Column 0 = Time in seconds
# Column 1 = Left shoulder roll in degrees
# Column 2 = Left elbow angle in degrees
# Column 3 = Right shoulder roll in degrees
# Column 4 = Right elbow angle in degrees
#
# Edit these values to design different movements.
# The intermediate positions are generated automatically.

KEYS = np.array(
    [
        [0.0, 35, -45, -35, -45],
        [0.5, 35, -45, -35, -45],
        [3.5, 35, -83, -35, -75],
        [6.0, 50, -83, -50, -75],
        [9.0, 35, -45, -35, -45],
        [10.0, 35, -45, -35, -45],
    ],
    dtype=float,
)


def generate(model, chains):
    """Generate virtual leader movements and RB5 responses."""

    # Load Taeuk's simulation settings.
    # Changes below exist only in memory.
    # His original YAML file remains unchanged.

    settings, _ = v.load_settings(v.REPO / "configs/sim.yaml")

    # Allow Cartesian movement in all three directions.
    settings.mapping.lock_azimuth = False

    # Align the leader's forward axis with the
    # follower's negative Y direction.
    settings.mapping.frame_yaw_deg = -90.0

    # One millimeter of leader movement requests
    # one millimeter of follower movement.
    settings.mapping.scale = 1.0

    dt = settings.servo.period_s

    # Check the trajectory definition before generating it.
    if (
        KEYS.ndim != 2
        or KEYS.shape[1] != 5
        or len(KEYS) < 2
        or not np.isfinite(KEYS).all()
        or np.any(np.diff(KEYS[:, 0]) <= 0)
        or KEYS[0, 0] != 0
    ):
        raise ValueError("Invalid trajectory keyframes.")

    # Create two independent control channels.
    # Each channel has its own mapper, clutch and follower.
    arms = [
        original.Channel(
            model,
            settings,
            side,
            chains[side],
        )
        for side in SIDES
    ]

    data = mj.MjData(model)

    poses = []

    # Include the final keyframe in the generated trajectory.
    total_frames = round(KEYS[-1, 0] / dt) + 1

    for frame in range(total_frames):
        t = frame * dt

        # Find the two keyframes surrounding the current time.
        k = np.searchsorted(KEYS[:, 0], t).clip(1, len(KEYS) - 1)

        start, end = KEYS[k - 1 : k + 1]

        # Normalize the current segment time to 0 through 1.
        u = np.clip(
            (t - start[0]) / (end[0] - start[0]),
            0.0,
            1.0,
        )

        # Quintic interpolation.
        # This allows the movement to accelerate and
        # decelerate smoothly between keyframes.
        blend = u**3 * (10 - 15 * u + 6 * u**2)

        joints = start[1:] + blend * (end[1:] - start[1:])

        # Process each leader independently.
        for arm, (roll, elbow) in zip(
            arms,
            joints.reshape(2, 2),
        ):
            # Each RB-Y1 leader has seven joints.
            # For this experiment, only shoulder roll
            # and elbow angles are varied.
            angles = np.deg2rad([0, roll, 0, elbow, 0, 0, 0])

            # Taeuk's clutch requires an initial released
            # state before engagement is accepted.
            pressed = frame >= 2

            arm.update(
                model,
                data,
                angles,
                pressed,
            )

        # Update MuJoCo's kinematic calculations.
        mj.mj_forward(model, data)

        # Independently verify that MuJoCo and the
        # analytical kinematic models agree.
        for arm, offset in zip(
            arms,
            (0.5, -0.5),
        ):
            # Transform the leader wrist position
            # into the MuJoCo world coordinate frame.
            wrist = BASE + TURN @ arm.hand.model.wrist_center_mm(arm.angles) / 1000

            np.testing.assert_allclose(
                data.body(arm.wrist).xpos,
                wrist,
                atol=1e-5,
                rtol=0,
            )

            # Convert analytical RB5 flange coordinates
            # from millimeters to world-frame meters.
            flange = arm.robot.tcp(arm.q)[0] / 1000 + [offset, 0, 0]

            np.testing.assert_allclose(
                data.site(arm.side + "_tip").xpos,
                flange,
                atol=1e-5,
                rtol=0,
            )

        # Store a separate copy of every joint configuration.
        poses.append(data.qpos.copy())

    return np.array(poses), dt


# ============================================================
# OPTIONAL REPLAY OF TAEUK'S RECORDED DEMONSTRATIONS
# ============================================================


def recorded(model, chains):
    """Load Episodes 65 and 66 using our existing replay code."""

    try:
        replay = import_module("24b_simultaneous")

    except ModuleNotFoundError as error:
        if error.name != "24b_simultaneous":
            raise

        replay = import_module("24_dual_replay")

    left_ids, left = replay.recording(model, "left", 65)

    right_ids, right = replay.recording(model, "right", 66)

    frames = np.arange(max(len(left), len(right)))

    poses = np.tile(
        model.qpos0,
        (len(frames), 1),
    )

    # The published dataset does not contain original
    # RB-Y1 joint angles. Keep the leader arms parked.
    for side, roll in zip(SIDES, (35, -35)):
        ids = [model.joint(name).id for name in chains[side]]

        poses[:, model.jnt_qposadr[ids]] = np.deg2rad([0, roll, 0, -45, 0, 0, 0])

    # Start both demonstrations simultaneously.
    # Hold the final pose of the shorter demonstration.
    poses[:, left_ids] = left[frames.clip(max=len(left) - 1)]

    poses[:, right_ids] = right[frames.clip(max=len(right) - 1)]

    return poses, 1 / replay.FPS


# ============================================================
# TRAJECTORY CONFIGURATION
# ============================================================

OUT = Path(__file__).resolve().parents[1] / "outputs"

# Each row represents one keyframe.
#
# Column 0 = Time in seconds
# Column 1 = Left shoulder roll in degrees
# Column 2 = Left elbow angle in degrees
# Column 3 = Right shoulder roll in degrees
# Column 4 = Right elbow angle in degrees
#
# Edit these values to design different movements.
# The intermediate positions are generated automatically.

KEYS = np.array(
    [
        [0.0, 35, -45, -35, -45],
        [0.5, 35, -45, -35, -45],
        [3.5, 35, -83, -35, -75],
        [6.0, 50, -83, -50, -75],
        [9.0, 35, -45, -35, -45],
        [10.0, 35, -45, -35, -45],
    ],
    dtype=float,
)


def generate(model, chains):
    """Generate virtual leader movements and RB5 responses."""

    # Load Taeuk's simulation settings.
    # Changes below exist only in memory.
    # His original YAML file remains unchanged.

    settings, _ = v.load_settings(v.REPO / "configs/sim.yaml")

    # Allow Cartesian movement in all three directions.
    settings.mapping.lock_azimuth = False

    # Align the leader's forward axis with the
    # follower's negative Y direction.
    settings.mapping.frame_yaw_deg = -90.0

    # One millimeter of leader movement requests
    # one millimeter of follower movement.
    settings.mapping.scale = 1.0

    dt = settings.servo.period_s

    # Check the trajectory definition before generating it.
    if (
        KEYS.ndim != 2
        or KEYS.shape[1] != 5
        or len(KEYS) < 2
        or not np.isfinite(KEYS).all()
        or np.any(np.diff(KEYS[:, 0]) <= 0)
        or KEYS[0, 0] != 0
    ):
        raise ValueError("Invalid trajectory keyframes.")

    # Create two independent control channels.
    # Each channel has its own mapper, clutch and follower.
    arms = [
        original.Channel(
            model,
            settings,
            side,
            chains[side],
        )
        for side in SIDES
    ]

    data = mj.MjData(model)

    poses = []

    # Include the final keyframe in the generated trajectory.
    total_frames = round(KEYS[-1, 0] / dt) + 1

    for frame in range(total_frames):
        t = frame * dt

        # Find the two keyframes surrounding the current time.
        k = np.searchsorted(KEYS[:, 0], t).clip(1, len(KEYS) - 1)

        start, end = KEYS[k - 1 : k + 1]

        # Normalize the current segment time to 0 through 1.
        u = np.clip(
            (t - start[0]) / (end[0] - start[0]),
            0.0,
            1.0,
        )

        # Quintic interpolation.
        # This allows the movement to accelerate and
        # decelerate smoothly between keyframes.
        blend = u**3 * (10 - 15 * u + 6 * u**2)

        joints = start[1:] + blend * (end[1:] - start[1:])

        # Process each leader independently.
        for arm, (roll, elbow) in zip(
            arms,
            joints.reshape(2, 2),
        ):
            # Each RB-Y1 leader has seven joints.
            # For this experiment, only shoulder roll
            # and elbow angles are varied.
            angles = np.deg2rad([0, roll, 0, elbow, 0, 0, 0])

            # Taeuk's clutch requires an initial released
            # state before engagement is accepted.
            pressed = frame >= 2

            arm.update(
                model,
                data,
                angles,
                pressed,
            )

        # Update MuJoCo's kinematic calculations.
        mj.mj_forward(model, data)

        # Independently verify that MuJoCo and the
        # analytical kinematic models agree.
        for arm, offset in zip(
            arms,
            (0.5, -0.5),
        ):
            # Transform the leader wrist position
            # into the MuJoCo world coordinate frame.
            wrist = BASE + TURN @ arm.hand.model.wrist_center_mm(arm.angles) / 1000

            np.testing.assert_allclose(
                data.body(arm.wrist).xpos,
                wrist,
                atol=1e-5,
                rtol=0,
            )

            # Convert analytical RB5 flange coordinates
            # from millimeters to world-frame meters.
            flange = arm.robot.tcp(arm.q)[0] / 1000 + [offset, 0, 0]

            np.testing.assert_allclose(
                data.site(arm.side + "_tip").xpos,
                flange,
                atol=1e-5,
                rtol=0,
            )

        # Store a separate copy of every joint configuration.
        poses.append(data.qpos.copy())

    return np.array(poses), dt


# ============================================================
# OPTIONAL REPLAY OF TAEUK'S RECORDED DEMONSTRATIONS
# ============================================================


def recorded(model, chains):
    """Load Episodes 65 and 66 using our existing replay code."""

    try:
        replay = import_module("24b_simultaneous")

    except ModuleNotFoundError as error:
        if error.name != "24b_simultaneous":
            raise

        replay = import_module("24_dual_replay")

    left_ids, left = replay.recording(model, "left", 65)

    right_ids, right = replay.recording(model, "right", 66)

    frames = np.arange(max(len(left), len(right)))

    poses = np.tile(
        model.qpos0,
        (len(frames), 1),
    )

    # The published dataset does not contain original
    # RB-Y1 joint angles. Keep the leader arms parked.
    for side, roll in zip(SIDES, (35, -35)):
        ids = [model.joint(name).id for name in chains[side]]

        poses[:, model.jnt_qposadr[ids]] = np.deg2rad([0, roll, 0, -45, 0, 0, 0])

    # Start both demonstrations simultaneously.
    # Hold the final pose of the shorter demonstration.
    poses[:, left_ids] = left[frames.clip(max=len(left) - 1)]

    poses[:, right_ids] = right[frames.clip(max=len(right) - 1)]

    return poses, 1 / replay.FPS


# ============================================================
# TRAJECTORY VALIDATION AND DATA RECORDING
# ============================================================


def prepare(use_recorded=False):
    """Validate the trajectory before opening the viewer."""

    model, chains, pairs = make_scene()

    data = mj.MjData(model)

    if use_recorded:
        poses, dt = recorded(model, chains)
    else:
        poses, dt = generate(model, chains)

    if not np.isfinite(poses).all():
        raise ValueError("Invalid joint values.")

    # Generated trajectories must remain inside
    # the original MuJoCo joint ranges.
    #
    # Recorded demonstrations are separately audited
    # by the existing Script 24 implementation.
    if not use_recorded:
        q = poses[:, model.jnt_qposadr]

        bad = (q < model.jnt_range[:, 0]) | (q > model.jnt_range[:, 1])

        if np.any(bad & model.jnt_limited.astype(bool)):
            raise ValueError("Generated trajectory exceeds joint limits.")

    points = []
    clearance = []

    for pose in poses:
        data.qpos[:] = pose

        mj.mj_forward(model, data)

        # Store both leader wrist positions and
        # both RB5 flange positions in millimeters.
        points.append(
            np.array(
                [
                    data.body("Link_6L").xpos,
                    data.body("Link_6R").xpos,
                    data.site("left_tip").xpos,
                    data.site("right_tip").xpos,
                ]
            )
            * 1000
        )

        # Evaluate the distances between the two RB5s
        # and between each arm and the opposite base.
        distances = (
            np.array(
                [
                    mj.mj_geomDistance(
                        model,
                        data,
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

        if not np.isfinite(distances).all():
            raise ValueError("Invalid collision distances.")

        # First 36 pairs are moving arm links.
        # Remaining 12 pairs involve opposite bases.
        clearance.append(
            [
                distances[:36].min(),
                distances[36:].min(),
            ]
        )

    points = np.array(points)

    clearance = np.array(clearance)

    # Measure displacement relative to each arm's
    # own starting position.
    delta = points - points[0]

    print("\n===== DASL SCRIPT 27 =====")

    print("Leader joints: 14")
    print("Follower joints: 12")
    print("Total joints:", model.njnt)
    print("Mounting separation: 1000 mm")
    print("Frames:", len(poses))
    print("Frequency:", round(1 / dt, 2), "Hz")

    if not use_recorded:
        # Compare leader movement with follower movement.
        # Absolute positions are different because the
        # robots occupy different locations in the scene.
        error = np.linalg.norm(
            delta[:, :2] - delta[:, 2:],
            axis=2,
        )

        print(
            "Peak translation error (mm):",
            error.max(axis=0).round(4),
        )

        print(
            "Maximum forward travel (mm):",
            (-delta[:, :, 1]).max(axis=0).round(2),
        )

        # Experimental tracking tolerance for this test.
        if error.max() > 1.0:
            raise ValueError(
                "Translation error exceeds 1 mm. "
                "Review the trajectory and controller limits."
            )

    print(
        "Minimum arm clearance (mm):",
        round(clearance[:, 0].min(), 3),
    )

    print(
        "Minimum opposite-base clearance (mm):",
        round(clearance[:, 1].min(), 3),
    )

    print("Hardware commands: NONE")

    # Create the output directory when necessary.
    OUT.mkdir(exist_ok=True)

    destination = OUT / (
        "aligned_recorded.csv" if use_recorded else "aligned_virtual.csv"
    )

    # Save the trajectory for later analysis.
    with destination.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(
            ["time_s"]
            + [model.joint(i).name + "_deg" for i in range(model.njnt)]
            + [
                f"{name}_d{axis}_mm"
                for name in (
                    "leader_L",
                    "leader_R",
                    "flange_L",
                    "flange_R",
                )
                for axis in "xyz"
            ]
            + [
                "arm_mm",
                "opposite_base_mm",
            ]
        )

        for i, pose in enumerate(poses):
            writer.writerow(
                [
                    i * dt,
                    *np.rad2deg(pose[model.jnt_qposadr]),
                    *delta[i].flatten(),
                    *clearance[i],
                ]
            )

    print("Trajectory saved:", destination)

    # Retain the report even when a trajectory fails.
    # Prevent playback if any sampled clearance is
    # below our experimental 50 mm threshold.
    if clearance.min() < 50.0:
        raise SystemExit("Clearance below 50 mm. Viewer withheld.")

    print("Sampled clearance check: PASSED")
    print("===========================\n")

    return model, poses, dt, points, clearance


# ============================================================
# CAMERA AND VISUAL MARKERS
# ============================================================


def camera(cam, top=False):
    """Look over the operator's shoulder toward the RB5s."""

    cam.azimuth = 270

    cam.elevation = -89 if top else -49

    cam.distance = 2.81

    cam.lookat[:] = [0, 0.31, 0.26]


def annotate(scene, points, frame, parked=False):
    """Draw arm labels, endpoint markers and motion trails."""

    if parked:
        names = (
            "L EP 65",
            "R EP 66",
            "L PARKED",
            "R PARKED",
        )

    else:
        names = (
            "L FOLLOWER",
            "R FOLLOWER",
            "L LEADER",
            "R LEADER",
        )

    def add(kind, size, position, color):
        """Add a temporary visual object to the viewer."""

        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Viewer geometry capacity exceeded.")

        geom = scene.geoms[scene.ngeom]

        mj.mjv_initGeom(
            geom,
            kind,
            np.array(size, dtype=float),
            np.array(position, dtype=float),
            np.eye(3).ravel(),
            np.array(color, dtype=np.float32),
        )

        scene.ngeom += 1

        return geom

    # Place labels near the associated robots.
    positions = [
        (0.78, 0, 1.07),
        (-0.26, 0, 1.07),
        (0.56, 1.14, 0.11),
        (-0.16, 1.14, 0.11),
    ]

    for name, position in zip(names, positions):
        label = add(
            mj.mjtGeom.mjGEOM_LABEL,
            [0, 0, 0],
            position,
            [1, 1, 1, 1],
        )

        label.label = name

    # Retain a short history of movement so that
    # the paths are easier to follow visually.
    history = points[max(0, frame - 110) : frame + 1]

    for index, track in enumerate(history.transpose(1, 0, 2)):
        if parked and index < 2:
            continue

        # Both left-hand endpoints are orange.
        # Both right-hand endpoints are blue.
        if index % 2 == 0:
            color = [1.0, 0.46, 0.01, 1]
        else:
            color = [0.02, 0.28, 1.0, 1]

        # Small spheres form the motion trail.
        for point in track[::3]:
            add(
                mj.mjtGeom.mjGEOM_SPHERE,
                [0.008, 0, 0],
                point / 1000,
                color,
            )

        # The larger sphere shows the current endpoint.
        add(
            mj.mjtGeom.mjGEOM_SPHERE,
            [0.033, 0, 0],
            track[-1] / 1000,
            color,
        )


# ============================================================
# MAIN SIMULATION VIEWER
# ============================================================


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Replay Taeuk's Episodes 65 and 66.",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate without opening MuJoCo.",
    )

    parser.add_argument(
        "--top",
        action="store_true",
        help="Start with an overhead camera.",
    )

    args = parser.parse_args()

    # Perform trajectory generation and validation
    # before launching the graphical viewer.
    model, poses, dt, points, clearance = prepare(args.recorded)

    if args.check:
        return

    import mujoco.viewer

    # Keyboard events are passed through a queue so
    # we can process them in the main simulation loop.
    events = SimpleQueue()

    data = mj.MjData(model)

    data.qpos[:] = poses[0]

    mj.mj_forward(model, data)

    print("===== VIEWER CONTROLS =====")
    print("P : Pause or resume")
    print("R : Restart playback")
    print("T : Toggle overhead view")
    print("===========================\n")

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=events.put,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        with viewer.lock():
            camera(viewer.cam, args.top)

        frame = 0
        paused = False
        top = args.top

        while viewer.is_running():
            start = time.monotonic()

            # Process keyboard commands.
            while not events.empty():
                key = events.get()

                if key == 80:
                    paused = not paused

                if key == 82:
                    frame = 0
                    paused = False

                if key == 84:
                    top = not top

                    with viewer.lock():
                        camera(viewer.cam, top)

            # Display the current validated pose.
            with viewer.lock():
                data.qpos[:] = poses[frame]

                data.time = frame * dt

                mj.mj_forward(model, data)

                # Remove previous visual annotations.
                viewer.user_scn.ngeom = 0

                annotate(
                    viewer.user_scn,
                    points,
                    frame,
                    args.recorded,
                )

            title = (
                "Episodes 65 + 66 | Leaders parked"
                if args.recorded
                else "Virtual leader inputs"
            )

            # Convert world coordinates into directions
            # that are intuitive from the operator's view.
            #
            # Forward = negative world Y
            # Left    = positive world X
            # Up      = positive world Z

            delta = (points[frame] - points[0])[:, [1, 0, 2]] * [-1, 1, 1]

            text = "Forward / Left / Up (mm)"

            for index, name in enumerate(("L hand", "R hand", "L RB5", "R RB5")):
                if args.recorded and index < 2:
                    continue

                values = "   ".join(f"{value:+.1f}" for value in delta[index])

                text += f"\n{name}   {values}"

            # Display live translations and clearance
            # directly inside MuJoCo.
            viewer.set_texts(
                [
                    (
                        None,
                        mj.mjtGridPos.mjGRID_TOPRIGHT,
                        text,
                        None,
                    ),
                    (
                        None,
                        mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                        (
                            f"{title}   {frame * dt:.2f} s\n"
                            f"Arm {clearance[frame, 0]:.1f} mm    "
                            f"Base {clearance[frame, 1]:.1f} mm\n"
                            "P pause   R replay   T top view"
                        ),
                        None,
                    ),
                ]
            )

            viewer.sync()

            # Hold the final pose until the user
            # restarts playback or closes the viewer.
            if not paused and frame < len(poses) - 1:
                frame += 1

            elapsed = time.monotonic() - start

            time.sleep(max(0.0, dt - elapsed))


if __name__ == "__main__":
    main()
