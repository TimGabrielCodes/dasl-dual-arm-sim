"""Reusable RB5 follower starting configurations."""

import numpy as np


# Candidate mirror transformation for the DASL shoulder mounting.
MIRROR_SIGNS = np.array([
    -1.0,  # Base
    -1.0,  # Shoulder
    -1.0,  # Elbow
    -1.0,  # Wrist 1
    -1.0,  # Wrist 2
     1.0,  # Wrist 3
])


def mirrored_ready_pose(ready):
    """Return left and right RB5 ready configurations.

    The input may use radians or degrees.
    Both outputs retain the input units.

    Intended for the symmetric DASL shoulder mounting.
    """

    ready = np.asarray(ready, dtype=float)

    if ready.shape != (6,):
        raise ValueError("Expected six RB5 joint angles.")

    if not np.isfinite(ready).all():
        raise ValueError("Invalid RB5 joint angles.")

    left = ready.copy()
    right = ready * MIRROR_SIGNS

    return np.stack([left, right])
