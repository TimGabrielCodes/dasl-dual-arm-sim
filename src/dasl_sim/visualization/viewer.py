"""Reusable MuJoCo passive viewer helper for DASL simulations.

Tested target: MuJoCo 4.2.0.

Responsibilities:
    - Manage passive viewer lifecycle
    - Configure default and overhead cameras
    - Handle keyboard events on the simulation thread
    - Support annotations and diagnostic overlays
    - Synchronize the viewer with simulation state

Robot controllers and physics remain outside this module.
"""

from __future__ import annotations

from contextlib import contextmanager
from queue import Empty, SimpleQueue
from typing import Callable, Iterator

import mujoco
import mujoco.viewer


CameraCallback = Callable[[mujoco.MjvCamera], None]
KeyCallback = Callable[[int], None]


class SimulationViewer:
    """Reusable wrapper around the MuJoCo passive viewer."""

    TOGGLE_CAMERA_KEY = 86  # GLFW_KEY_T

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        camera_callback: CameraCallback | None = None,
        top_camera_callback: CameraCallback | None = None,
        key_callback: KeyCallback | None = None,
        show_left_ui: bool = True,
        show_right_ui: bool = True,
    ) -> None:
        self.model = model
        self.data = data

        self.camera_callback = camera_callback
        self.top_camera_callback = top_camera_callback
        self.key_callback = key_callback

        self.show_left_ui = show_left_ui
        self.show_right_ui = show_right_ui

        self._context = None
        self._viewer = None

        # Keyboard callbacks run in the viewer's thread.
        # Queue events for processing in the main simulation loop.
        self._key_events: SimpleQueue[int] = SimpleQueue()

        # Track the selected camera mode.
        self._top_view = False

    def __enter__(self) -> SimulationViewer:
        """Launch the viewer and configure the initial camera."""
        if self._viewer is not None:
            raise RuntimeError("Viewer is already running.")

        self._top_view = False

        self._context = mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self._on_key,
            show_left_ui=self.show_left_ui,
            show_right_ui=self.show_right_ui,
        )

        try:
            self._viewer = self._context.__enter__()

            if self.camera_callback is not None:
                self.set_camera(self.camera_callback)

        except Exception:
            self.close()
            raise

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release viewer resources on context exit."""
        self.close()

    def _require_viewer(self):
        """Return the active viewer or raise a useful error."""
        if self._viewer is None:
            raise RuntimeError(
                "Viewer is not running. Use 'with SimulationViewer(...)'."
            )

        return self._viewer

    def is_running(self) -> bool:
        """Return whether the viewer window is open."""
        return self._require_viewer().is_running()

    def _on_key(self, key: int) -> None:
        """Receive keyboard events without modifying viewer state."""
        self._key_events.put(key)

    def process_keyboard_events(self) -> None:
        """Handle pending keyboard events in the simulation thread."""
        while True:
            try:
                key = self._key_events.get_nowait()
            except Empty:
                break

            # T toggles cameras when both presets are configured.
            if (
                key == self.TOGGLE_CAMERA_KEY
                and self.camera_callback is not None
                and self.top_camera_callback is not None
            ):
                self._top_view = not self._top_view

                callback = (
                    self.top_camera_callback if self._top_view else self.camera_callback
                )

                self.set_camera(callback)

                mode = "TOP VIEW" if self._top_view else "DEFAULT VIEW"
                print(f"Camera: {mode}")

            # Forward unhandled keys to the caller's callback.
            elif self.key_callback is not None:
                self.key_callback(key)

    def sync(self) -> None:
        """Process keyboard events and synchronize viewer state."""
        self.process_keyboard_events()
        self._require_viewer().sync()

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Protect concurrent viewer, model, and data access."""
        viewer = self._require_viewer()

        with viewer.lock():
            yield

    @property
    def cam(self) -> mujoco.MjvCamera:
        """Access the viewer's MuJoCo camera."""
        return self._require_viewer().cam

    @property
    def user_scn(self):
        """Access custom visualization geometry."""
        return self._require_viewer().user_scn

    @property
    def is_top_view(self) -> bool:
        """Return True when the overhead camera is selected."""
        return self._top_view

    def set_camera(self, callback: CameraCallback) -> None:
        """Apply a camera preset under the viewer lock."""
        with self.lock():
            callback(self.cam)

    def clear_annotations(self) -> None:
        """Clear all custom scene annotations."""
        with self.lock():
            self.user_scn.ngeom = 0

    def set_texts(self, texts) -> None:
        """Display diagnostic text overlays."""
        self._require_viewer().set_texts(texts)

    def clear_texts(self) -> None:
        """Remove diagnostic text overlays."""
        self._require_viewer().clear_texts()

    def close(self) -> None:
        """Release the viewer context and its resources."""
        context = self._context

        self._context = None
        self._viewer = None

        if context is not None:
            context.__exit__(None, None, None)
