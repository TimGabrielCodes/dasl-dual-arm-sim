"""Resolve upstream modules without changing the global Python path."""

from ..paths import REPO


folder = REPO / "teleop"

if not (folder / "kinematics.py").is_file():
    raise FileNotFoundError(
        f"Check DASL_TELEOP_ROOT. Missing teleop package at {folder}"
    )

__path__.append(str(folder))
