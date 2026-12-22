"""Joint-attached name annotations for DASL-RB5-Sim.

Labels follow MuJoCo joint anchors without modifying the
robot model, controller state, or simulation physics.
"""

from __future__ import annotations

import re

import mujoco as mj
import numpy as np


class JointLabels:
    """Render human-readable joint names in the MuJoCo scene."""

    LEADER_NAMES = {
        "Shoulder_Pitch": "Shoulder Pitch",
        "Shoulder_Roll": "Shoulder Roll",
        "Shoulder_Yaw": "Shoulder Yaw",
        "Elbow": "Elbow",
        "Wrist_Yaw1": "Wrist Yaw 1",
        "Wrist_Pitch": "Wrist Pitch",
        "Wrist_Yaw2": "Wrist Yaw 2",
    }

    FOLLOWER_NAMES = {
        "base": "Base",
        "shoulder": "Shoulder",
        "elbow": "Elbow",
        "wrist1": "Wrist 1",
        "wrist2": "Wrist 2",
        "wrist3": "Wrist 3",
    }

    def __init__(self, model: mj.MjModel):
        self.model = model

        self.identity = np.eye(3, dtype=np.float64).flatten()
        self.size = np.zeros(3, dtype=np.float64)

        # Neutral engineering visualization colors.
        self.text_color = np.array(
            [1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )

        self.line_color = np.array(
            [0.72, 0.80, 0.88, 0.75],
            dtype=np.float32,
        )

        # Resolve joint names once during initialization.
        self.joints = []

        for joint_id in range(model.njnt):
            name = model.joint(joint_id).name

            if not name:
                continue

            resolved = self._resolve_name(name)

            if resolved is not None:
                label, side = resolved
                self.joints.append((joint_id, label, side))

    @classmethod
    def _resolve_name(cls, name: str):
        """Translate model identifiers into readable labels."""

        leader = re.fullmatch(r"J\d+_(.+)_([LR])", name)

        if leader:
            description, side = leader.groups()
            label = cls.LEADER_NAMES.get(description)

            if label is not None:
                return label, side

        follower = re.fullmatch(r"(left|right)_(.+)", name)

        if follower:
            side, description = follower.groups()
            label = cls.FOLLOWER_NAMES.get(description)

            if label is not None:
                return label, "L" if side == "left" else "R"

        return None



    def _draw_label(self, scene, position, text):
        """Create a native MuJoCo text annotation."""

        geom = scene.geoms[scene.ngeom]

        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_LABEL,
            self.size,
            position,
            self.identity,
            self.text_color,
        )

        geom.label = text

        scene.ngeom += 1

    def draw(self, scene, data, camera):
        """Place names directly at their joint anchors."""

        for joint_id, label, _ in self.joints:
            if scene.ngeom >= scene.maxgeom:
                break

            anchor = data.xanchor[joint_id].copy()

            self._draw_label(
                scene,
                anchor,
                label,
            )
