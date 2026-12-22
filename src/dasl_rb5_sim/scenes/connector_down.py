"""Simulation profile for the proposed DASL mounting orientation."""

from dataclasses import dataclass, field

from .mount_trial import MountTrial
from .side_by_side import SideBySide


@dataclass(frozen=True)
class ConnectorDown(MountTrial):
    """Local twists have opposite signs because the mounts face outward."""

    left_twist_deg: float = field(default=-90.0, init=False)
    right_twist_deg: float = field(default=90.0, init=False)

    # Simulation initialization only. Keep this out of controller settings.
    # The mirrored pair targets +/-410, -220, 1120 mm in the default rig.
    simulation_left_ready_deg = (70.136, -1.378, 117.632, 63.761, -109.876, 0.0)

    def __post_init__(self):
        super().__post_init__()
        if (self.left_pitch, self.right_pitch) != (90., -90.):
            raise ValueError("Use MountTrial for non-standard pitch")


def add_mount_argument(parser):
    parser.add_argument(
        "--mount", choices=("original", "connector-down"), default="original",
        help="Select simulation geometry and reset poses. No controller changes.",
    )


def make_workstation(name):
    if name == "original":
        return SideBySide()
    if name == "connector-down":
        return ConnectorDown()
    raise ValueError(f"Unsupported mount: {name}")
