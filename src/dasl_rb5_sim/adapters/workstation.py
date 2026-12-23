"""RB5 teleoperation integration for rotated workstation mounts."""

from copy import deepcopy

import numpy as np

from dasl_rb5_sim.adapters.rb5_teleop import RB5TeleopAdapter
from dasl_rb5_sim.robots.poses import mirrored_ready_pose


class MountedLeader:
    """Convert mapped Cartesian translations into the RB5 base frame."""

    def __init__(self, hand, origin, rotation, leader_to_world=None):
        self.hand = hand

        # Cartesian controller coordinates are millimeters.
        self.origin = np.asarray(
            origin, dtype=float
        ).copy()

        # Inverse of the mounting rotation.
        self.world_to_base = np.asarray(
            rotation, dtype=float
        ).T.copy()

        self.leader_to_world = (
            np.eye(3, dtype=float)
            if leader_to_world is None
            else np.asarray(
                leader_to_world, dtype=float
            ).copy()
        )

        if self.leader_to_world.shape != (3, 3):
            raise ValueError(
                "leader_to_world must be 3x3"
            )

        if not np.allclose(
            self.leader_to_world.T
            @ self.leader_to_world,
            np.eye(3),
        ):
            raise ValueError(
                "leader_to_world is not orthogonal"
            )

        if not np.isclose(
            np.linalg.det(self.leader_to_world),
            1.0,
        ):
            raise ValueError(
                "leader_to_world must be a proper rotation"
            )


    def __getattr__(self, name):
        """Preserve access to the original leader interface."""

        hand = object.__getattribute__(self, "hand")

        return getattr(hand, name)

    def update(self, angles, raw):
        """Transform the requested displacement into local coordinates."""

        # Reuse the original leader mapping and clutch logic.
        mapped = self.hand.update(angles, raw)

        # Preserve the initial position while rotating displacement.
        displacement = np.asarray(mapped) - self.origin

        return (
            self.origin
            + self.world_to_base
            @ self.leader_to_world
            @ displacement
        )


class WorkstationAdapter(RB5TeleopAdapter):
    """Initialize independent controllers for the DASL workstation."""

    def __init__(self, workstation):
        super().__init__()

        self.workstation = workstation

        # Change simulation initialization only. Recovery still seeds each
        # new channel from its last accepted pose, without a second twist.
        original = np.asarray(
            getattr(workstation, "simulation_left_ready_deg",
                    self.settings.ready_pose.joints_deg),
            dtype=float,
        )

        self.ready_poses = mirrored_ready_pose(original)

    def create_channel(self, model, side, chain):
        """Initialize one RB5 controller with its own ready pose."""

        if side not in self._control.SIDES:
            raise ValueError(f"Unknown robot side: {side}")

        index = self._control.SIDES.index(side)

        # Independent in-memory settings for each controller.
        settings = deepcopy(self.settings)

        yaw = getattr(
            self.workstation, "leader_world_yaw_deg", None
        )

        if yaw is not None:
            settings.mapping.frame_yaw_deg = float(yaw)
            settings.mapping.scale = 0.7
            settings.mapping.speed_mm_s = 120.0
            settings.mapping.speed_tangential_mm_s = 120.0
            settings.mapping.accel_mm_s2 = 750.0

        settings.ready_pose.joints_deg = (
            self.ready_poses[index].tolist()
        )

        # Initialize the planner, kinematics and clutch using
        # the correct starting configuration for this arm.
        channel = self._control.Channel(
            model,
            settings,
            side,
            chain,
            kinematics_factory=self.kinematics_factory,
        )

        # Record the actual world mounting position.
        channel.mount = self.workstation.position(side)
        channel.rotation = self.workstation.rotation(side)

        # Compensate for the rotated mounting frame.
        channel.hand = MountedLeader(
            channel.hand,
            channel.start,
            self.workstation.rotation(side),
        )

        if getattr(self.workstation, "adaptive_control", False):
            from .adaptive_follower import AdaptiveWorldFollower

            channel.plan = AdaptiveWorldFollower(
                settings,
                channel.robot,
                channel.q,
                self.workstation,
                side,
            )

        elif getattr(self.workstation, "world_control", False):
            from .world_follower import WorldFollower

            channel.plan = WorldFollower(
                settings,
                channel.robot,
                channel.q,
                self.workstation,
                side,
            )

        return channel
