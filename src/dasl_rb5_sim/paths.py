"""Local asset defaults with overrides for installed packages."""

import os
from pathlib import Path


project = Path(__file__).resolve().parents[2]
dev = project.parent


def dependency(name, asset):
    # Prefer a populated submodule. Keep the existing lab layout usable.
    checkout = project / "external" / name
    return checkout if (checkout / asset).is_file() else dev / name

REPO = Path(
    os.getenv(
        "DASL_TELEOP_ROOT",
        dependency("rb5-lunchbox-packing", "assets/leader_arm/model.urdf"),
    )
).expanduser().resolve()

URDF = Path(
    os.getenv(
        "DASL_LEADER_URDF",
        REPO / "assets/leader_arm/model.urdf",
    )
).expanduser().resolve()

MODEL_PATH = Path(
    os.getenv(
        "DASL_RB5_XML",
        dependency("rbpodo_ros2", "rbpodo_description/meshes/rb5_850e/collision/rb5_850e.xml")
        / "rbpodo_description/meshes/rb5_850e/collision/rb5_850e.xml",
    )
).expanduser().resolve()
