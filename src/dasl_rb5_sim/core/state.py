"""Shared state and command handling for DASL simulations."""

from __future__ import annotations

from queue import Empty, SimpleQueue
from threading import Event, Lock
from typing import Any


class SimulationState:
    """Store UI commands and thread-safe visualization preferences."""

    def __init__(self) -> None:
        self.commands: SimpleQueue[Any] = SimpleQueue()

        self._lock = Lock()

        self._markers = Event()
        self._markers.set()

        self._layers = {
            "Joint labels": True,
            "Motion mapping": True,
            "Clearance": True,
        }

        self._details = ("", "", "")
        self._status = "Starting MuJoCo..."

    def send_command(self, command: Any) -> None:
        """Queue a request for the simulation thread."""
        self.commands.put(command)

    def drain_commands(self) -> list[Any]:
        """Retrieve all pending UI requests in arrival order."""
        result = []

        while True:
            try:
                result.append(self.commands.get_nowait())
            except Empty:
                break

        return result

    def set_markers(self, visible: bool) -> None:
        """Enable or disable endpoint markers and trails."""
        if visible:
            self._markers.set()
        else:
            self._markers.clear()

    def markers_visible(self) -> bool:
        """Return the current marker visibility."""
        return self._markers.is_set()

    def set_layers(self, values: dict[str, bool]) -> None:
        """Update diagnostic layer visibility."""
        with self._lock:
            self._layers.update(values)

    def get_layers(self) -> dict[str, bool]:
        """Return a snapshot of the diagnostic preferences."""
        with self._lock:
            return self._layers.copy()

    def set_details(self, details: tuple[str, ...]) -> None:
        """Store the latest simulation measurements."""
        with self._lock:
            self._details = details

    def get_details(self) -> tuple[str, ...]:
        """Return the latest measurements."""
        with self._lock:
            return self._details

    def set_status(self, status: str) -> None:
        """Store the latest simulation status message."""
        with self._lock:
            self._status = status

    def get_status(self) -> str:
        """Return the latest simulation status."""
        with self._lock:
            return self._status

    def read_details(self) -> str:
        """Format enabled measurements for the dashboard."""
        with self._lock:
            return "\n\n".join(
                text
                for text, enabled in zip(
                    self._details,
                    self._layers.values(),
                )
                if enabled
            )
