"""Visualization layer management for DASL-RB5-Sim."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass
class VisualizationLayers:
    """Manage independent visualization preferences."""

    enabled: bool = True
    joint_labels: bool = True
    markers: bool = True
    trails: bool = False
    frames: bool = False
    collision_geometry: bool = False

    LAYERS: ClassVar[tuple[str, ...]] = (
        "joint_labels",
        "markers",
        "trails",
        "frames",
        "collision_geometry",
    )

    def visible(self, name: str) -> bool:
        """Return effective layer visibility."""
        self._validate(name)
        return self.enabled and getattr(self, name)

    def toggle(self, name: str) -> bool:
        """Toggle an individual visualization layer."""
        self._validate(name)

        value = not getattr(self, name)
        setattr(self, name, value)

        return value

    def toggle_all(self) -> bool:
        """Toggle all layers while preserving preferences."""
        self.enabled = not self.enabled
        return self.enabled

    def reset(self) -> None:
        """Restore default visualization preferences."""
        defaults = type(self)()
        self.enabled = defaults.enabled

        for name in self.LAYERS:
            setattr(self, name, getattr(defaults, name))

    def snapshot(self) -> dict[str, bool]:
        """Return all effective visualization settings."""
        return {
            name: self.visible(name)
            for name in self.LAYERS
        }

    def _validate(self, name: str) -> None:
        """Reject unsupported visualization layers."""
        if name not in self.LAYERS:
            raise ValueError(
                f"Unknown visualization layer: {name}"
            )
