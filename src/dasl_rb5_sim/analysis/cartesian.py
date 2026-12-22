"""Cartesian trajectories in world coordinates."""

import numpy as np

from dasl_rb5_sim import Simulation


def cartesian_metrics(samples):
    """Calculate Cartesian trajectory statistics.

    Parameters
    ----------
    samples:
        World positions in meters, shaped (N, 2, 3).

        Axis 0 contains measurement frames.
        Axis 1 contains left and right arms.
        Axis 2 contains XYZ coordinates.

    Returns
    -------
    Dictionary containing measurements in millimeters.
    """

    xyz = np.asarray(samples, dtype=float) * 1000

    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (2, 3)
        or len(xyz) < 2
    ):
        raise ValueError(
            "Expected at least two frames shaped (N, 2, 3)"
        )

    if not np.isfinite(xyz).all():
        raise ValueError(
            "Non-finite Cartesian coordinates"
        )

    # Distances relative to the initial position.
    distances = np.linalg.norm(
        xyz - xyz[0],
        axis=2,
    )

    # Distance traveled between consecutive samples.
    increments = np.diff(xyz, axis=0)

    return {
        "length_mm": np.linalg.norm(
            increments,
            axis=2,
        ).sum(axis=0),

        "displacement_mm": distances[-1],

        "excursion_mm": distances.max(axis=0),

        "min_mm": xyz.min(axis=0),

        "max_mm": xyz.max(axis=0),
    }


class CartesianSimulation(Simulation):
    """Record accepted simulation positions for analysis."""

    def __init__(self, **kwargs):
        self.samples = []
        self.leader_samples = []
        self.timestamps = []
        self.errors = []

        super().__init__(**kwargs)

    def record(self):
        """Capture endpoint coordinates and verify kinematics."""

        observation = self.observe()

        actual = observation["follower_endpoints"].copy()

        expected = []

        for arm in self.arms:

            # Analytical RB5 forward kinematics.
            local = arm.robot.tcp(arm.q)[0] / 1000

            # Transform into the workstation world frame.
            world = arm.mount + arm.rotation @ local
            expected.append(world)

        expected = np.asarray(expected)

        error_mm = np.linalg.norm(
            actual - expected,
            axis=1,
        ) * 1000

        self.errors.append(error_mm)
        self.samples.append(actual)

        # Record both RB-Y1 wrist centers in world coordinates.
        # Use the same accepted simulation frame as the followers.
        leader_positions = np.array([
            self.data.body(arm.wrist).xpos.copy()
            for arm in self.arms
        ])

        self.leader_samples.append(leader_positions)
        self.timestamps.append(observation["time"])

    def reset(self):
        """Begin a fresh recording after each reset."""

        super().reset()

        self.samples.clear()
        self.leader_samples.clear()
        self.timestamps.clear()
        self.errors.clear()

        self.record()

    def step(self, *args, **kwargs):
        """Record only successfully accepted configurations."""

        result = super().step(*args, **kwargs)

        if result["accepted"]:
            self.record()

        return result


