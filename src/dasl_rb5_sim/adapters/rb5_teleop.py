"""RB5 teleoperation adapter for Dasl-RB5-Sim.

Integrates the existing DASL RB5 teleoperation implementation.

Original repository:
    https://github.com/sunuk00/rb5-lunchbox-packing

Original teleoperation implementation:
    Taeuk Sun, DASL, UNLV.

This adapter provides simulation control channels only.
"""

from importlib import import_module


class RB5TeleopAdapter:
    """Provide access to the existing RB5 teleoperation stack."""

    def __init__(self):
        # Reuse our existing four-arm integration.
        self._control = import_module("25_four_arms")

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

        return self._control.Channel(
            model,
            self.settings,
            side,
            chain,
        )

    def create_channels(self, model, chains, sides):
        """Create independent channels for the requested arms."""
        return [
            self.create_channel(model, side, chains[side])
            for side in sides
        ]

    def describe(self) -> None:
        """Print the active simulation backend configuration."""
        print("\n===== DASL RB5 TELEOPERATION =====")
        print("Adapter:", type(self).__name__)
        print("Repository:", self.repository)
        print("Configuration:", self.config_path)
        print("Control period:", self.period, "seconds")
        print("Mode: Simulation")
        print("=================================\n")
