"""DASL workstation calibrated from physical measurements."""

from dataclasses import dataclass

import numpy as np

from .connector_down import ConnectorDown


INCH = 0.0254


@dataclass(frozen=True)
class DASLWorkstation(ConnectorDown):
    """Measured laboratory workstation geometry.

    All dimensions are expressed in meters.
    Original robot mounting rotations are preserved.
    """

    # Measured table dimensions.
    table_height: float = 32.0 * INCH
    table_width: float = 40.0 * INCH
    table_depth: float = 51.0 * INCH

    # Measured RB5 base geometry.
    shoulder_height: float = 64.0 * INCH
    shoulder_width: float = 9.3 * INCH

    # Offset from the horizontal table center.
    shoulder_y: float = 16.0 * INCH

    # Central support geometry.
    support_height: float = 29.0 * INCH
    support_spacing: float = 4.4 * INCH
    support_depth: float = 6.0 * INCH

    # Shoulder assembly.
    shoulder_beam_width: float = 8.2 * INCH
    shoulder_beam_depth: float = 6.0 * INCH

    # Height inferred from mounting and support heights.
    shoulder_beam_height: float = 6.0 * INCH

    # Mounting plates.
    plate_width: float = 6.0 * INCH
    plate_height: float = 6.0 * INCH
    plate_thickness: float = 0.5 * INCH

    # Vertical separation of horizontal frame rails.
    rail_spacing: float = 20.0 * INCH

    def position(self, side):
        """Measured robot mounting origin in world coordinates."""
        position = super().position(side).copy()
        position[1] = self.shoulder_y
        return position

    def build(self, world):
        """Build the calibrated workstation."""
        super().build(world)

        body = world.find("body[@name='dasl_workstation']")

        if body is None:
            raise RuntimeError("Workstation frame not found")

        def update(name, center, dimensions):
            geom = body.find(f"geom[@name='{name}']")

            if geom is None:
                raise RuntimeError(f"Missing geometry: {name}")

            geom.set(
                "pos",
                " ".join(map(str, center)),
            )

            # MuJoCo box sizes represent half-dimensions.
            geom.set(
                "size",
                " ".join(map(str, np.asarray(dimensions) / 2)),
            )

        h = self.table_height
        w = self.table_width
        d = self.table_depth

        # Retain existing profile estimates until measured.
        leg = 0.05
        rail = 0.04

        # Place legs inside the measured outer dimensions.
        for i, sx in enumerate((-1, 1)):
            for j, sy in enumerate((-1, 1)):
                update(
                    f"leg_{i}_{j}",
                    (
                        sx * (w - leg) / 2,
                        sy * (d - leg) / 2,
                        h / 2,
                    ),
                    (leg, leg, h),
                )

        # Upper and lower horizontal rails.
        upper_z = h - rail / 2
        lower_z = upper_z - self.rail_spacing

        for level, z in enumerate((lower_z, upper_z)):
            for i, sign in enumerate((-1, 1)):
                update(
                    f"side_rail_{level}_{i}",
                    (sign * (w - rail) / 2, 0, z),
                    (rail, d, rail),
                )

                update(
                    f"cross_rail_{level}_{i}",
                    (0, sign * (d - rail) / 2, z),
                    (w, rail, rail),
                )

        # Central rails and vertical shoulder supports.
        for i, sign in enumerate((-1, 1)):
            x = sign * self.support_spacing / 2

            update(
                f"center_rail_{i}",
                (x, 0, upper_z),
                (rail, d, rail),
            )

            update(
                f"shoulder_support_{i}",
                (
                    x,
                    self.shoulder_y,
                    h + self.support_height / 2,
                ),
                (
                    rail,
                    self.support_depth,
                    self.support_height,
                ),
            )

        # Open shoulder assembly with two horizontal rails.
        import copy

        rail_height = 1.75 * INCH

        separation = (
            self.shoulder_beam_height - rail_height
        ) / 2

        update(
            "shoulder_crossbeam",
            (
                0,
                self.shoulder_y,
                self.shoulder_height - separation,
            ),
            (
                self.shoulder_beam_width,
                self.shoulder_beam_depth,
                rail_height,
            ),
        )

        lower = body.find(
            "geom[@name='shoulder_crossbeam']"
        )

        upper = copy.deepcopy(lower)
        upper.set("name", "shoulder_crossbeam_upper")
        body.append(upper)

        update(
            "shoulder_crossbeam_upper",
            (
                0,
                self.shoulder_y,
                self.shoulder_height + separation,
            ),
            (
                self.shoulder_beam_width,
                self.shoulder_beam_depth,
                rail_height,
            ),
        )

        # Individual robot mounting plates.
        for side, sign in (("left", 1), ("right", -1)):
            update(
                f"{side}_mounting_plate",
                (
                    sign * (
                        self.shoulder_width / 2
                        - self.plate_thickness / 2
                    ),
                    self.shoulder_y,
                    self.shoulder_height,
                ),
                (
                    self.plate_thickness,
                    self.plate_width,
                    self.plate_height,
                ),
            )
