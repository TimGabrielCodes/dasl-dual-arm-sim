"""Local asset defaults with overrides for installed packages."""

import os
from pathlib import Path


dev = Path(__file__).resolve().parents[3]

REPO = Path(
    os.getenv(
        "DASL_TELEOP_ROOT",
        dev / "rb5-lunchbox-packing",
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
        dev / "rbpodo_ros2/rbpodo_description/meshes/rb5_850e/collision/rb5_850e.xml",
    )
).expanduser().resolve()
