"""Smoke test for the reusable DASL MuJoCo viewer.

Launches a simple falling cube to validate viewer initialization,
camera configuration, simulation stepping, and clean shutdown.
"""

import time

import mujoco

from dasl_arms_sim.visualization.viewer import SimulationViewer

XML = """
<mujoco model="viewer_smoke_test">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <worldbody>
        <light pos="0 0 3"/>

        <geom name="floor"
              type="plane"
              size="2 2 0.1"
              rgba="0.3 0.4 0.5 1"/>

        <body name="cube" pos="0 0 1">
            <freejoint/>
            <geom type="box"
                  size="0.1 0.1 0.1"
                  mass="1"
                  rgba="0.2 0.7 0.9 1"/>
        </body>
    </worldbody>
</mujoco>
"""


def configure_camera(cam) -> None:
    """Set a useful starting camera position."""
    cam.lookat[:] = [0.0, 0.0, 0.5]
    cam.distance = 2.5
    cam.azimuth = 135
    cam.elevation = -25


def main() -> None:
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    print("DASL Viewer Helper Test")
    print("MuJoCo version:", mujoco.__version__)
    print("Close the viewer window to exit.")

    with SimulationViewer(
        model,
        data,
        camera_callback=configure_camera,
    ) as viewer:
        while viewer.is_running():
            start = time.monotonic()

            # Protect simulation state from concurrent viewer access.
            with viewer.lock():
                mujoco.mj_step(model, data)

            # Update the graphical viewer.
            viewer.sync()

            # Keep the simulation close to real-time speed.
            elapsed = time.monotonic() - start
            time.sleep(max(0.0, model.opt.timestep - elapsed))

    print("Viewer closed successfully.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
