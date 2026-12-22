"""RB5 teleoperation adapter for Dasl-RB5-Sim.

Integrates the existing DASL RB5 teleoperation implementation.

Original repository:
    https://github.com/sunuk00/rb5-lunchbox-packing

Original teleoperation implementation:
    Taeuk Sun, DASL, UNLV.

This adapter provides simulation control channels only.
"""



class RB5TeleopAdapter:
    """Provide access to the existing RB5 teleoperation stack."""

    def __init__(self):
        # Reuse our existing four-arm integration.
        from . import channel
        self._control = channel
        self.kinematics_factory = None
        self.ready_poses = None

        # Script 21 resolves the original teleoperation repository.
        self._leader = self._control.v

        self.repository = self._leader.REPO
        self.config_path = self.repository / "configs/sim.yaml"

        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Missing teleoperation configuration: {self.config_path}"
            )

        # Load the existing simulation settings.
        self.settings, _ = self._leader.load_settings(
            self.config_path
        )

        # Preserve the aligned coordinate mapping from Script 28c.
        self.settings.mapping.lock_azimuth = False
        self.settings.mapping.frame_yaw_deg = -90.0
        self.settings.mapping.scale = 1.0

    @property
    def period(self) -> float:
        """Return the configured control period in seconds."""
        return self.settings.servo.period_s

    def create_channel(self, model, side, chain):
        """Create one independent leader-follower channel."""
        if side not in self._control.SIDES:
            raise ValueError(f"Unknown robot side: {side}")

        settings = self.settings

        if self.ready_poses is not None:

            from copy import deepcopy

            settings = deepcopy(settings)

            index = self._control.SIDES.index(side)

            settings.ready_pose.joints_deg = (
                self.ready_poses[index].tolist()
            )

        return self._control.Channel(
            model,
            settings,
            side,
            chain,
            kinematics_factory=self.kinematics_factory,
        )

    def create_channels(self, model, chains, sides):
        """Create independent channels for the requested arms."""
        return [
            self.create_channel(model, side, chains[side])
            for side in sides
        ]

    def recovery_channels(
        self,
        model,
        chains,
        arms,
        angles,
        enabled,
    ):
        """Build independent controllers at the accepted pose."""

        from copy import copy

        # Preserve the original reset configuration.
        backend = copy(self)

        backend.ready_poses = [
            arm.q.copy()
            for arm in arms
        ]

        fresh = backend.create_channels(
            model,
            chains,
            [arm.side for arm in arms],
        )

        # Establish controller references without applying
        # movement to either simulated follower.
        for arm, q, engaged in zip(
            fresh,
            angles,
            enabled,
            strict=True,
        ):

            for pressed in (False, engaged, engaged):

                arm.hand.update(
                    q,
                    self._leader.handle(pressed, 500),
                )

        return fresh

    def describe(self) -> None:
        """Print the active simulation backend configuration."""
        print("\n===== DASL RB5 TELEOPERATION =====")
        print("Adapter:", type(self).__name__)
        print("Repository:", self.repository)
        print("Configuration:", self.config_path)
        print("Control period:", self.period, "seconds")
        print("Mode: Simulation")
        print("=================================\n")
