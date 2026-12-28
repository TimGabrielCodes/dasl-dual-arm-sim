"""CB06 joint-angle representations for simulation diagnostics.

This module does not validate physical mechanical joint limits.
"""

import numpy as np


def wrap_degrees(angles_deg):
    """Represent angles in [-180, 180) degrees."""
    angles = np.asarray(angles_deg, dtype=float)

    if angles.shape != (6,):
        raise ValueError("Expected six joint angles")

    if not np.isfinite(angles).all():
        raise ValueError("Non-finite joint angles")

    return (angles + 180.0) % 360.0 - 180.0


def cb06_to_simulation_radians(angles_deg):
    """Convert raw CB06 angles to wrapped radians.

    Assumes matching joint axes and zero offsets.
    This assumption must be verified against the physical robot.
    """
    return np.deg2rad(wrap_degrees(angles_deg))
