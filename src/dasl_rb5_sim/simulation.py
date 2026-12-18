"""Public simulation interface for Dasl-RB5-Sim.

Supports headless execution and optional MuJoCo visualization.
"""

from __future__ import annotations

import mujoco as mj

from dasl_rb5_sim.core.engine import Simulation as SimulationEngine


class Simulation(SimulationEngine):
    """DASL RB5 simulation with optional graphical visualization."""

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
        # Initialize viewer attributes before the engine calls reset.

        from dasl_rb5_sim.visualization.layers import VisualizationLayers

        self.layers = VisualizationLayers(joint_labels=False)
        self._joint_labels = None

        self._viewer_enabled = viewer
        self._viewer = None
        self._display_data = None
        self._closed = False

        super().__init__(
            workstation=workstation,
            workstation_clearance=workstation_clearance,
            planner_factory=planner_factory,
            kinematics_factory=kinematics_factory,
            collision_monitor=collision_monitor,
        )

    def __enter__(self):
        """Open the optional viewer when entering the context."""
        if self._closed:
            raise RuntimeError("Simulation has already been closed.")

        if self._viewer_enabled:
            self.open_viewer()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release graphical resources automatically."""
        self.close()

    def open_viewer(self):
        """Launch the existing reusable MuJoCo viewer."""
        if self._closed:
            raise RuntimeError("Simulation is closed.")

        if self._viewer is not None:
            return

        # Import graphical dependencies only when requested.
        from dasl_rb5_sim.visualization.viewer import SimulationViewer

        # Maintain a stable data object for the graphical viewer.
        self._display_data = mj.MjData(self.model)

        self._display_data.qpos[:] = self.data.qpos
        self._display_data.time = self.data.time

        mj.mj_forward(self.model, self._display_data)

        # Reuse the existing aligned camera configurations.
        def configure_camera(cam, top):
            """Select camera settings for the active environment."""

            if self.workstation is None:
                self.scene.camera(cam, top=top)
                return

            rig = self.workstation

            leader_x = getattr(rig, "leader_x", 0.0)
            leader_y = getattr(rig, "leader_y", 0.0)

            cam.lookat[:] = [
                leader_x / 2,
                leader_y / 2,
                rig.shoulder_height * 0.60,
            ]

            cam.distance = max(
                3.4,
                2.45 + abs(leader_x),
            )

            cam.azimuth = 90
            cam.elevation = -89 if top else -14

        def default_camera(cam):
            configure_camera(cam, False)

        def overhead_camera(cam):
            configure_camera(cam, True)

        from dasl_rb5_sim.visualization.joint_labels import JointLabels

        self._joint_labels = JointLabels(self.model)

        viewer = SimulationViewer(
            self.model,
            self._display_data,
            camera_callback=default_camera,
            top_camera_callback=overhead_camera,
            show_left_ui=True,
            show_right_ui=True,
        )

        viewer.__enter__()
        self._viewer = viewer

    def is_running(self) -> bool:
        """Return whether the simulation remains active."""
        if self._closed:
            return False

        if self._viewer is None:
            return True

        return self._viewer.is_running()


    def render(self) -> None:
        """Display only the latest accepted simulation pose."""
        if self._viewer is None:
            return

        if not self._viewer.is_running():
            return

        with self._viewer.lock():
            self._display_data.qpos[:] = self.data.qpos
            self._display_data.time = self.data.time

            mj.mj_forward(
                self.model,
                self._display_data,
            )

            # Rebuild custom annotations for the current pose.
            scene = self._viewer.user_scn
            scene.ngeom = 0

            if (
                self.layers.visible("joint_labels")
                and self._joint_labels is not None
            ):
                self._joint_labels.draw(
                    scene,
                    self._display_data,
                    self._viewer.cam,
                )

        # Synchronize graphics outside the viewer lock.
        self._viewer.sync()

    def reset(self) -> None:
        """Reset the engine and refresh the optional viewer."""
        if self._closed:
            raise RuntimeError("Simulation is closed.")

        super().reset()
        self.render()

    def step(self, leader_targets, clutches=(True, True), *, reanchor=False) -> dict:
        """Execute one validated control interval."""
        if self._closed:
            raise RuntimeError("Simulation is closed.")

        result = super().step(
            leader_targets,
            clutches=clutches,
            reanchor=reanchor,
        )

        # Rejected movements retain the previously accepted pose.
        self.render()

        return result

    def close(self) -> None:
        """Close the simulation and release viewer resources."""
        if self._closed:
            return

        try:
            if self._viewer is not None:
                self._viewer.close()
        finally:
            self._viewer = None
            self._display_data = None
            self._closed = True
