"""DASL 25. Two virtual RB-Y1 hands drive two RB5s. Offline only.

Requires Script 21, rb5_model.py and Taeuk Sun's rb5-lunchbox-packing.
Leader kinematics from the Rainbow Robotics leader URDF. Display shapes
are illustrative. No serial, network, robot, or gripper drivers.
"""

import argparse
import time
import xml.etree.ElementTree as ET
from importlib import import_module
from queue import SimpleQueue

import mujoco as mj
import numpy as np
from rb5_model import MODEL_PATH

v = import_module("21_virtual_leader")
from teleop.follow import TargetFollower
from teleop.kinematics import zyx_from_rot

SIDES = ("left", "right")
BASE = np.array([0.0, -1.27, 0.59])
TURN = np.array([[0.0, -1, 0], [1.0, 0, 0], [0, 0, 1]])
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


def make_scene():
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
    stand = ET.SubElement(
        world, "body", name="leader", pos=" ".join(map(str, BASE)), quat="1 0 0 1"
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

    spec = mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    children = []
    for side, x in zip(SIDES, (-0.5, 0.5)):
        child = mj.MjSpec.from_file(str(MODEL_PATH))
        children.append(child)
        child.worldbody.geoms[0].name = "mount"
        child.body("link6").add_site(
            name="tip",
            pos=[0, -0.0967, 0],
            size=[0.009, 0, 0],
            rgba=[1, 0.54, 0.07, 1] if x < 0 else [0.14, 0.41, 0.98, 1],
        )
        spec.attach(
            child,
            prefix=side + "_",
            suffix="",
            frame=spec.worldbody.add_frame(pos=[x, 0, 0]),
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


class Channel:
    """One clutch, mapping, limited Cartesian planner and kinematic follower."""

    def __init__(self, m, settings, side, chain):
        self.side = side
        self.index = SIDES.index(side)
        self.mount = np.array([self.index - 0.5, 0, 0])
        self.wrist = "Link_6" + ("L", "R")[self.index]
        self.leader = [m.joint(n).id for n in chain]
        self.follower = [m.joint(side + "_" + n).id for n in JOINTS]
        self.q = np.array(settings.ready_pose.joints_deg, dtype=float)
        self.robot = v.RB5Model(np.zeros(3))
        self.start, rotation = self.robot.tcp(self.q)
        self.plan = TargetFollower(
            settings, self.robot, np.r_[self.start, zyx_from_rot(rotation)]
        )
        self.hand = v.VirtualRBY1Arm(side, settings, self.start.copy())

    def update(self, m, d, angles, pressed):
        self.angles = angles
        goal = self.hand.update(angles, v.handle(pressed, 500))
        p, r = self.robot.tcp(self.q)
        step = self.plan.step(goal, np.r_[p, zyx_from_rot(r)], self.q)

        # Preserve the original teleoperation planner diagnostics.
        self.planner_flags = dict(step.flags)

        # Local RB5 Cartesian coordinates in millimeters.
        self.requested_tcp_mm = np.asarray(
            goal, dtype=float
        ).copy()

        self.planned_tcp_mm = np.asarray(
            step.target, dtype=float
        ).copy()

        # Preserve the workspace-constrained request separately.
        self.workspace_tcp_mm = self.plan.cyl.clamp(
            self.requested_tcp_mm
        ).copy()

        if step.stop:
            raise RuntimeError(f"{self.side} planner stopped: {step.stop}")
        # Integrate the planned local displacement using Taeuk's Jacobian.
        dyaw = self.plan.rpy[2] - zyx_from_rot(r)[2]
        dq = self.robot.predict(
            self.q, step.target - p, dyaw_deg=(dyaw + 180) % 360 - 180
        )
        self.q += dq
        d.qpos[m.jnt_qposadr[self.leader]] = angles
        d.qpos[m.jnt_qposadr[self.follower]] = np.deg2rad(self.q)

    def verify(self, d):
        wrist = BASE + TURN @ self.hand.model.wrist_center_mm(self.angles) / 1000
        self.actual = (d.site(self.side + "_tip").xpos - self.mount) * 1000
        if np.linalg.norm(wrist - d.body(self.wrist).xpos) > 1e-5:
            raise ValueError("Leader frame mismatch")
        if np.linalg.norm(self.actual - self.robot.tcp(self.q)[0]) > 0.01:
            raise ValueError("RB5 flange frame mismatch")


def inputs(i):
    """Independent elbow inputs. Both start together, then test each clutch."""

    def ramp(begin):
        t = np.clip((i - begin) / 100, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    a = np.zeros((2, 7))
    a[:, 1] = np.deg2rad([40.0, -40.0])  # Spread the elbows for a clear front view.
    a[0, 3] = np.deg2rad(-45 - 33 * ramp(25) + 25 * ramp(160) - 22 * ramp(305))
    a[1, 3] = np.deg2rad(-45 - 25 * ramp(25) - 20 * ramp(160) + 25 * ramp(305))
    return a, [i >= 3 and not 145 <= i < 280, i >= 3 and not 290 <= i < 420]


def camera(cam):
    cam.azimuth, cam.elevation, cam.distance = 90, -43, 2.43
    cam.lookat[:] = [0, -0.63, 0.31]


def run(check):
    settings, _ = v.load_settings(v.REPO / "configs/sim.yaml")
    m, chains, pairs = make_scene()
    d = mj.MjData(m)
    arms = [Channel(m, settings, s, chains[s]) for s in SIDES]
    dt = settings.servo.period_s
    limits = m.jnt_range
    history = []
    mins = np.full(2, np.inf)

    def tick(i, enabled):
        angles, pressed = inputs(i)
        for k, arm in enumerate(arms):
            arm.update(m, d, angles[k], pressed[k] and enabled[k])
        q = d.qpos[m.jnt_qposadr]
        if not np.isfinite(q).all() or np.any(
            m.jnt_limited.astype(bool) & ((q < limits[:, 0]) | (q > limits[:, 1]))
        ):
            raise RuntimeError(f"Joint check failed at {i}")
        d.time = i * dt
        mj.mj_forward(m, d)
        for arm in arms:
            arm.verify(d)
        dist = (
            np.array([mj.mj_geomDistance(m, d, a, b, 10.0, None) for a, b in pairs])
            * 1000
        )
        if not np.isfinite(dist).all() or dist.min() < 50:
            raise RuntimeError(f"Clearance stop at frame {i}: {dist.min():.2f} mm")
        mins[:] = np.minimum(mins, [dist[:36].min(), dist[36:].min()])
        history.append([a.actual.copy() for a in arms])
        return dist[:36].min(), dist[36:].min()

    print("DASL 25 | Virtual leaders | 26 joints | No hardware commands")
    if check:
        for i in range(451):
            tick(i, [True, True])
        h = np.array(history)
        for start, end, held in [(155, 270, 0), (300, 415, 1)]:
            travel = np.linalg.norm(h[start : end + 1] - h[start], axis=2).max(axis=0)
            print("Left / right flange excursion (mm)", travel.round(3))
            if travel[held] > 0.1 or travel[1 - held] < 10:
                raise RuntimeError("Clutch isolation test failed")
        print("Minimum arm / opposite-base distances (mm)", mins.round(3))
        print(
            "451 frames | FK, joint ranges, clutch isolation and sampled clearance passed"
        )
        return

    import mujoco.viewer

    events = SimpleQueue()
    enabled = [True, True]
    paused = False
    print("1 / 2 inhibit or restore left / right clutch. P pauses. Close to exit.")
    tick(0, enabled)
    with mujoco.viewer.launch_passive(
        m, d, key_callback=events.put, show_left_ui=True, show_right_ui=True
    ) as viewer:
        with viewer.lock():
            camera(viewer.cam)
            labels(viewer.user_scn)
        i = 0
        clearance = mins.copy()
        while viewer.is_running():
            start = time.monotonic()
            while not events.empty():
                key = events.get()
                if key in (49, 50):
                    enabled[key - 49] = not enabled[key - 49]
                if key == 82 and i > 450:
                    arms = [Channel(m, settings, s, chains[s]) for s in SIDES]
                    history.clear()
                    i, paused, enabled = 0, False, [True, True]
                if key == 80:
                    paused = not paused
            if not paused and i <= 450:
                with viewer.lock():
                    clearance = tick(i, enabled)
                i += 1
            status = ["ON" if a.hand.clutch.engaged else "OFF" for a in arms]
            phase = "Complete" if i > 450 else "Paused" if paused else "Running"
            viewer.set_texts(
                (
                    None,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    f"{phase}   |   L clutch {status[0]}    R clutch {status[1]}\n"
                    f"Arm {clearance[0]:.1f} mm    Base {clearance[1]:.1f} mm\n"
                    "1 / 2 clutch permission    P pause    R replay",
                    None,
                )
            )
            viewer.sync()
            time.sleep(max(0, dt - time.monotonic() + start))


def labels(scene):
    """Display role labels at the fixed arm bases."""
    scene.ngeom = 0
    for title, xyz in [
        ("L  FOLLOWER", [-0.78, 0, 0.80]),
        ("R  FOLLOWER", [0.26, 0, 0.80]),
        ("L  LEADER", [-0.55, -1.27, 0.12]),
        ("R  LEADER", [0.17, -1.27, 0.12]),
    ]:
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_LABEL,
            np.zeros(3),
            np.array(xyz),
            np.eye(3).ravel(),
            np.array([1, 1, 1, 1], dtype=np.float32),
        )
        g.label = title
        scene.ngeom += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
