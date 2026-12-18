"""Core simulation engine for Dasl-RB5-Sim.

Provides programmatic access to the dual RB-Y1 leader
and dual RB5 follower simulation environment.

No Gradio interface or graphical viewer is required.
No physical robot commands are issued.
"""

from __future__ import annotations

from importlib import import_module

import mujoco as mj
import numpy as np

from dasl_rb5_sim.adapters.rb5_teleop import RB5TeleopAdapter


class Simulation:
    """Manage the DASL four-arm simulation environment."""

    def __init__(self) -> None:
        # Reuse the existing aligned four-arm scene.
        self.scene = import_module("27_aligned")

        # Use the existing DASL teleoperation implementation.
        self.backend = RB5TeleopAdapter()

        # Read the configured control period.
        self.dt = self.backend.period

        # Create the MuJoCo environment.
        self.model, self.chains, self.pairs = (
            self.scene.make_scene()
        )

        # Preserve the validated starting leader configuration.
        # Angles are expressed in degrees at this boundary.
        self.home = np.array(
            [
                [0, 35, 0, -45, 0, 0, 0],
                [0, -35, 0, -45, 0, 0, 0],
            ],
            dtype=float,
        )

        # Initialize both independent control channels.
        self.reset()

    def reset(self) -> None:
        """Restore both leaders and followers to their initial poses."""

        # Use fresh data to avoid retaining previous simulation state.
        data = mj.MjData(self.model)

        arms = self.backend.create_channels(
            self.model,
            self.chains,
            self.scene.SIDES,
        )

        # Preserve the original clutch initialization sequence.
        # Release once, then engage twice.
        for pressed in (False, True, True):
            for arm, angles in zip(arms, self.home):
                arm.update(
                    self.model,
                    data,
                    np.deg2rad(angles),
                    pressed,
                )

        # Calculate body and endpoint positions.
        mj.mj_forward(self.model, data)

        # Validate the initial joint configuration.
        positions = data.qpos[self.model.jnt_qposadr]
        limits = self.model.jnt_range
        limited = self.model.jnt_limited.astype(bool)

        outside = (
            (positions < limits[:, 0])
            | (positions > limits[:, 1])
        )

        if not np.isfinite(positions).all():
            raise ValueError("Non-finite initial joint positions.")

        if np.any(outside & limited):
            raise ValueError("Initial pose exceeds joint limits.")

        # Preserve the existing monitored clearance threshold.
        distances = np.array(
            [
                mj.mj_geomDistance(
                    self.model, data, a, b, 10.0, None
                )
                for a, b in self.pairs
            ]
        )

        if (
            distances.size == 0
            or not np.isfinite(distances).all()
            or distances.min() < 0.05
        ):
            raise ValueError("Invalid initial RB5 clearance.")

        # Publish the pose only after validation succeeds.
        self.data = data
        self.arms = arms

        self.current = self.home.copy()
        self.target = self.home.copy()
        self.enabled = [True, True]

    def observe(self) -> dict:
        """Return an independent snapshot of the robot positions.

        Units:
            Joint positions: radians
            Endpoint positions: meters in the world frame
            Time: seconds

        Arm order:
            Row 0: left
            Row 1: right
        """

        leaders = []
        followers = []
        endpoints = []

        for arm in self.arms:
            leader_ids = self.model.jnt_qposadr[arm.leader]
            follower_ids = self.model.jnt_qposadr[arm.follower]

            leaders.append(
                self.data.qpos[leader_ids].copy()
            )

            followers.append(
                self.data.qpos[follower_ids].copy()
            )

            endpoints.append(
                self.data.site(
                    arm.side + "_tip"
                ).xpos.copy()
            )

        return {
            "time": float(self.data.time),
            "dt": float(self.dt),
            "leader_positions": np.array(leaders),
            "follower_positions": np.array(followers),
            "follower_endpoints": np.array(endpoints),
        }
