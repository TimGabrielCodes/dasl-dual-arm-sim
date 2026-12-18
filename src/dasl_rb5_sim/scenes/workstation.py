"""Configurable dual-RB5 research workstation."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class Workstation:
    """Workstation dimensions in meters and angles in degrees."""

    shoulder_height: float = 1.50
    shoulder_width: float = 0.20

    table_height: float = 0.80
    table_width: float = 1.20
    table_depth: float = 1.20

    left_pitch: float = 90.0
    right_pitch: float = -90.0

    def __post_init__(self):
        dimensions = (
            self.shoulder_height,
            self.shoulder_width,
            self.table_height,
            self.table_width,
            self.table_depth,
        )

        if not all(np.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError("Invalid workstation dimensions.")

        if self.shoulder_height <= self.table_height:
            raise ValueError("Shoulders must be above the frame.")

        if not np.isfinite([self.left_pitch, self.right_pitch]).all():
            raise ValueError("Invalid mounting angles.")

    def position(self, side):
        """Return the mounting origin in world coordinates."""

        if side not in ("left", "right"):
            raise ValueError("Unknown arm side.")

        sign = 1 if side == "left" else -1

        return np.array([
            sign * self.shoulder_width / 2,
            0.0,
            self.shoulder_height,
        ])

    def rotation(self, side):
        """Return the local-to-world rotation matrix."""

        if side not in ("left", "right"):
            raise ValueError("Unknown arm side.")

        angle = np.deg2rad(
            self.left_pitch if side == "left"
            else self.right_pitch
        )

        c = np.cos(angle)
        s = np.sin(angle)

        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c],
        ])

    def to_world(self, side, point):
        """Convert a local Cartesian position to world coordinates."""

        return self.position(side) + self.rotation(side) @ point

    def frame(self, spec, side):
        """Create the mounting frame for an RB5 model."""

        angle = np.deg2rad(
            self.left_pitch if side == "left"
            else self.right_pitch
        )

        frame = spec.worldbody.add_frame(
            pos=self.position(side).tolist(),
        )

        # MuJoCo quaternion ordering is w, x, y, z.
        frame.quat = [
            np.cos(angle / 2),
            0.0,
            np.sin(angle / 2),
            0.0,
        ]

        return frame

    def build(self, world):
        """Construct the visual aluminum workstation frame."""

        aluminum = ".68 .72 .77 1"
        dark = ".12 .16 .21 1"

        body = ET.SubElement(
            world,
            "body",
            name="dasl_workstation",
        )

        def beam(name, center, dimensions, color=aluminum):
            """Create a box using full physical dimensions."""

            ET.SubElement(
                body,
                "geom",
                name=name,
                type="box",
                pos=" ".join(map(str, center)),
                size=" ".join(str(v / 2) for v in dimensions),
                rgba=color,
                contype="0",
                conaffinity="0",
            )

        h = self.table_height
        w = self.table_width
        d = self.table_depth
        shoulder = self.shoulder_height

        # Four vertical workstation legs.
        for i, x in enumerate((-w / 2, w / 2)):
            for j, y in enumerate((-d / 2, d / 2)):
                beam(
                    f"leg_{i}_{j}",
                    (x, y, h / 2),
                    (.05, .05, h),
                    dark,
                )

        # Upper and lower horizontal frame rails.
        for level, z in enumerate((.10, h)):
            for i, x in enumerate((-w / 2, w / 2)):
                beam(
                    f"side_rail_{level}_{i}",
                    (x, 0, z),
                    (.04, d, .04),
                )

            for i, y in enumerate((-d / 2, d / 2)):
                beam(
                    f"cross_rail_{level}_{i}",
                    (0, y, z),
                    (w, .04, .04),
                )

        # Twin central supports like the laboratory workstation.
        spacing = min(.065, self.shoulder_width / 3)

        for i, x in enumerate((-spacing, spacing)):
            beam(
                f"center_rail_{i}",
                (x, 0, h),
                (.04, d, .04),
            )

            beam(
                f"shoulder_support_{i}",
                (x, 0, (h + shoulder) / 2),
                (.04, .06, shoulder - h),
            )

        # Shared shoulder assembly.
        beam(
            "shoulder_crossbeam",
            (0, 0, shoulder),
            (self.shoulder_width, .12, .12),
        )

        # Robot mounting plates.
        for side in ("left", "right"):
            sign = 1 if side == "left" else -1

            beam(
                f"{side}_mounting_plate",
                (
                    sign * (self.shoulder_width / 2 - .01),
                    0,
                    shoulder,
                ),
                (.02, .18, .18),
                dark,
            )
