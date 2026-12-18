"""Aligned four-arm scene and default camera."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..paths import MODEL_PATH, URDF


SIDES = ("left", "right")

FLAT_X = {"left": 0.5, "right": -0.5}

BASE = np.array([0.0, 1.14, 0.59])

INK = ".09 .15 .22 1"

GOLD = "1 .54 .07 1"

BLUE = ".14 .41 .98 1"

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
    for path in (MODEL_PATH, URDF):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing scene asset: {path}"
            )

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
    urdf = ET.parse(URDF)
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

def camera(cam, top=False):
    """Look over the operator's shoulder toward the RB5s."""

    cam.azimuth = 270

    cam.elevation = -89 if top else -49

    cam.distance = 2.81

    cam.lookat[:] = [0, 0.31, 0.26]
