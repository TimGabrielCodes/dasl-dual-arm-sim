"""Public simulation interface for DASL-RB5-Sim.

Supports:
    - Headless simulation
    - Interactive MuJoCo visualization
    - Camera switching
    - Joint annotations
    - Live experiment diagnostics
    - Leader and follower trajectory visualization
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .core.engine import Simulation as SimulationEngine
from .core.run import debug_interval
from .diagnostics.live import LiveDebug
from .visualization.layers import VisualizationLayers
from .visualization.trails import TrajectoryTrails


class Simulation(SimulationEngine):
    """DASL dual-arm simulation with optional visualization."""

    # GLFW keyboard code for F9.
    TRAILS_KEY = 298

    # ============================================================
    # INITIALIZATION
    # ============================================================

    def __init__(
        self,
        *,
        viewer: bool = False,
        workstation=None,
        workstation_clearance=0.020,
        planner_factory=None,
        kinematics_factory=None,
        collision_monitor=None,
    ):

        # Initialize visualization preferences before
        # the simulation engine calls reset().
        self.layers = VisualizationLayers(
            joint_labels=False,
        )

        self._joint_labels = None

        # Viewer configuration.
        self._viewer_enabled = viewer
        self._viewer = None
        self._display_data = None
        self._closed = False

        # Optional live diagnostics.
        self._live = None

        # Initialize the existing simulation engine.
        super().__init__(
            workstation=workstation,
            workstation_clearance=workstation_clearance,
            planner_factory=planner_factory,
            kinematics_factory=kinematics_factory,
            collision_monitor=collision_monitor,
        )

    # ============================================================
    # CONTEXT MANAGEMENT
    # ============================================================

    def __enter__(self):
        """Open the optional viewer when entering the context."""

        if self._closed:
            raise RuntimeError("Simulation has already been closed.")

        if self._viewer_enabled:
            self.open_viewer()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        """Release graphical resources automatically."""

        self.close()

    # ============================================================
    # KEYBOARD CONTROLS
    # ============================================================

    def _on_key(self, key):
        """Handle additional visualization shortcuts.

        V:
            Camera switching is handled by SimulationViewer.

        F9:
            Toggle leader and follower trajectories.
        """

        if key == self.TRAILS_KEY:
            enabled = self.layers.toggle("trails")

            print(
                "Trajectories:",
                "ON" if enabled else "OFF",
                flush=True,
            )

    # ============================================================
    # VIEWER INITIALIZATION
    # ============================================================

    def open_viewer(self):
        """Launch the reusable MuJoCo viewer."""

        if self._closed:
            raise RuntimeError("Simulation is closed.")

        if self._viewer is not None:
            return

        # Import graphical components only when requested.
        from .visualization.joint_labels import JointLabels
        from .visualization.viewer import SimulationViewer

        # Maintain a stable visualization data object.
        self._display_data = mj.MjData(self.model)

        self._display_data.qpos[:] = self.data.qpos
        self._display_data.time = self.data.time

        mj.mj_forward(
            self.model,
            self._display_data,
        )

        # ========================================================
        # CAMERA CONFIGURATION
        # ========================================================

        def configure_camera(cam, top):
            """Configure the appropriate simulation camera."""

            rig = self.workstation

            # Use the default aligned scene camera when
            # a workstation is not configured.
            if rig is None:
                self.scene.camera(
                    cam,
                    top=top,
                )

                return

            # Obtain the leader assembly location.
            x = getattr(rig, "leader_x", 0.0)
            y = getattr(rig, "leader_y", 0.0)

            # Center the view between leaders and followers.
            cam.lookat[:] = [
                x / 2,
                y / 2,
                rig.shoulder_height * 0.60,
            ]

            # Adjust the camera to fit the workstation.
            cam.distance = max(
                3.4,
                2.45 + abs(x),
            )

            cam.azimuth = 90

            # Switch between overhead and perspective views.
            cam.elevation = -89 if top else -14

        # ========================================================
        # JOINT ANNOTATIONS
        # ========================================================

        self._joint_labels = JointLabels(
            self.model,
        )

        # ========================================================
        # LAUNCH VIEWER
        # ========================================================

        viewer = SimulationViewer(
            self.model,
            self._display_data,
            # Existing camera callbacks.
            camera_callback=lambda cam: configure_camera(
                cam,
                False,
            ),
            top_camera_callback=lambda cam: configure_camera(
                cam,
                True,
            ),
            # Additional keyboard commands.
            key_callback=self._on_key,
            show_left_ui=True,
            show_right_ui=True,
        )

        viewer.__enter__()

        self._viewer = viewer

        print("\n===== VIEWER CONTROLS =====")
        print("V  : Toggle overhead camera")
        print("F9 : Toggle trajectories")
        print("===========================\n")

    # ============================================================
    # SIMULATION STATUS
    # ============================================================

    def is_running(self) -> bool:
        """Return whether the simulation remains active."""

        if self._closed:
            return False

        # Headless simulations remain active until closed.
        return self._viewer is None or self._viewer.is_running()

    # ============================================================
    # VISUALIZATION
    # ============================================================

    def render(self) -> None:
        """Display the latest accepted simulation pose."""

        viewer = self._viewer

        # Skip visualization during headless execution.
        if viewer is None:
            return

        if not viewer.is_running():
            return

        # Process pending keyboard shortcuts before drawing.
        # This happens outside the viewer lock.
        viewer.process_keyboard_events()

        with viewer.lock():
            # ----------------------------------------------------
            # SYNCHRONIZE SIMULATION STATE
            # ----------------------------------------------------

            self._display_data.qpos[:] = self.data.qpos
            self._display_data.time = self.data.time

            mj.mj_forward(
                self.model,
                self._display_data,
            )

            # Clear the previous visualization geometry.
            scene = viewer.user_scn

            scene.ngeom = 0

            # ----------------------------------------------------
            # JOINT LABELS
            # ----------------------------------------------------

            if self.layers.visible("joint_labels") and self._joint_labels is not None:
                self._joint_labels.draw(
                    scene,
                    self._display_data,
                    viewer.cam,
                )

            # ----------------------------------------------------
            # LEADER AND FOLLOWER TRAJECTORIES
            # ----------------------------------------------------

            if self.layers.visible("trails"):
                self._trails.draw(scene)

        # Synchronize graphics outside the viewer lock.
        viewer.sync()

    # ============================================================
    # SIMULATION RESET
    # ============================================================

    def reset(self) -> None:
        """Reset the simulation, trajectories and diagnostics."""

        if self._closed:
            raise RuntimeError("Simulation is closed.")

        # Reset the existing simulation engine.
        super().reset()

        # Clear previous trajectory history.
        # Preserve the user's visualization preferences.
        self._trails = TrajectoryTrails()

        # Retrieve the active experiment's debug interval.
        interval = debug_interval()

        # Reset live diagnostic measurements.
        self._live = (
            LiveDebug(
                self.observe(),
                interval,
            )
            if interval
            else None
        )

        # Refresh the visualization.
        self.render()

    # ============================================================
    # SIMULATION STEP
    # ============================================================

    def step(
        self,
        leader_targets,
        clutches=(True, True),
        *,
        reanchor=False,
    ) -> dict:
        """Execute one validated simulation control interval.

        Parameters
        ----------
        leader_targets:
            Requested leader joint angles in radians.
            Expected shape is (2, 7), left arm first.

        clutches:
            Independent left and right clutch states.

        reanchor:
            Request controller re-anchoring during recovery.

        Returns
        -------
        dict
            Simulation result containing acceptance status,
            observations, rejection reason and clearance.
        """

        if self._closed:
            raise RuntimeError("Simulation is closed.")

        # Execute the existing simulation engine.
        # All safety validation remains inside the engine.
        result = super().step(
            leader_targets,
            clutches=clutches,
            reanchor=reanchor,
        )

        # --------------------------------------------------------
        # TRAJECTORY ACQUISITION
        # --------------------------------------------------------

        # Continue recording trajectory points while hidden.
        # F9 can therefore restore the recent trajectory history.
        #
        # Only accepted simulation steps are included.
        # Headless experiments skip visualization acquisition.

        if self._viewer is not None and result["accepted"]:
            self._trails.sample(
                self,
                np.asarray(
                    leader_targets,
                    dtype=float,
                ),
                result["observation"],
            )

        # --------------------------------------------------------
        # LIVE EXPERIMENT DIAGNOSTICS
        # --------------------------------------------------------

        if self._live is not None:
            self._live.update(
                result,
                self.arms,
            )

        # --------------------------------------------------------
        # VISUALIZATION
        # --------------------------------------------------------

        # Rejected movements retain the previous accepted pose.
        self.render()

        return result

    # ============================================================
    # RESOURCE CLEANUP
    # ============================================================

    def close(self) -> None:
        """Close the simulation and release viewer resources."""

        if self._closed:
            return

        try:
            if self._viewer is not None:
                self._viewer.close()

        finally:
            # Release visualization references.
            self._viewer = None
            self._display_data = None

            # Release diagnostics references.
            self._live = None

            # Mark the simulation as closed.
            self._closed = True
