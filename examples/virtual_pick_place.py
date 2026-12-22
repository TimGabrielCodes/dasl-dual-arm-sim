"""Autonomous RB5 pick-and-place with virtual grasping.

Simulation only.
No physical hardware communication.
No physical gripper required.
"""

import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from dasl_rb5_sim import Simulation

from dasl_rb5_sim.scenes.side_by_side import (
    SideBySide,
)

from dasl_rb5_sim.visualization.viewer import (
    SimulationViewer,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

# All world coordinates are expressed in meters.

PICK = np.array([-0.350, -0.320, 0.865])

PLACE = np.array([-0.450, -0.320, 0.865])

LIFT = np.array([0.0, 0.0, 0.100])

# Virtual pickup point below the RB5 flange.
OFFSET = np.array([0.0, 0.0, 0.150])

# Maximum permitted endpoint error.
TOLERANCE = 0.002

# Initial Cartesian target.
goal = PICK + LIFT + OFFSET


# ============================================================
# 2. WORKSTATION AND OBJECTS
# ============================================================

class PickPlaceTable(SideBySide):
    """Extend the existing DASL workstation."""

    def build(self, world):

        # Preserve the existing workstation and leader stand.
        super().build(world)

        frame = world.find(
            "body[@name='dasl_workstation']"
        )

        if frame is None:
            raise RuntimeError("Workstation body missing.")

        # Visual geometry with no contact dynamics.
        visual = {
            "contype": "0",
            "conaffinity": "0",
        }

        # ----------------------------------------------------
        # TABLETOP
        # ----------------------------------------------------

        ET.SubElement(
            frame,
            "geom",
            name="top_panel",
            type="box",
            pos="0 0 .830",
            size=".60 .60 .010",
            rgba=".38 .45 .51 1",
            **visual,
        )

        # ----------------------------------------------------
        # GREEN DESTINATION MARKER
        # ----------------------------------------------------

        ET.SubElement(
            world,
            "site",
            name="placement_zone",
            type="box",
            pos="-.45 -.32 .841",
            size=".040 .040 .001",
            rgba=".10 .85 .42 .85",
        )

        # ----------------------------------------------------
        # MOVABLE ORANGE CUBE
        # ----------------------------------------------------

        # A mocap body allows us to reposition the cube
        # without adding joints to our 26-joint robot model.

        box = ET.SubElement(
            world,
            "body",
            name="cargo",
            mocap="true",
            pos="-.35 -.32 .865",
        )

        ET.SubElement(
            box,
            "geom",
            name="orange_cube",
            type="box",
            size=".025 .025 .025",
            rgba="1 .36 .04 1",
            **visual,
        )

        # ----------------------------------------------------
        # VIRTUAL PICKUP TOOL
        # ----------------------------------------------------

        # Cyan line connecting the flange to the pickup point.

        marker = ET.SubElement(
            world,
            "body",
            name="pickup",
            mocap="true",
            pos="-.35 -.32 1.115",
        )

        ET.SubElement(
            marker,
            "geom",
            type="capsule",
            size=".004",
            fromto="0 0 0 0 0 -.125",
            rgba=".05 .85 1 1",
            **visual,
        )


rig = PickPlaceTable()


# ============================================================
# 3. CARTESIAN MOTION PLANNER
# ============================================================

class PickPlacePlanner:
    """Control the right arm using world-frame targets."""

    def __init__(self, side):
        self.side = side

    def plan(self, state):

        # Keep the left RB5 stationary.
        if self.side == "left":
            return state.current_m.copy()

        # Transform the world target into the individual
        # RB5 base coordinate system.

        rotation = rig.rotation("right")
        mount = rig.position("right")

        return rotation.T @ (goal - mount)


# ============================================================
# 4. VIEWER CONFIGURATION
# ============================================================

def camera(cam, top=False):
    """Focus the viewer on the manipulation workspace."""

    cam.lookat[:] = [-0.36, -0.25, 1.06]

    cam.distance = 1.35

    cam.azimuth = 60

    cam.elevation = -89 if top else -23


# ============================================================
# 5. MANIPULATION EXPERIMENT
# ============================================================

def main():

    global goal

    print("\n===== DASL VIRTUAL PICK AND PLACE =====")
    print("MuJoCo:", mj.__version__)
    print("Active arm: RIGHT")
    print("Gripper: VIRTUAL")
    print("Hardware commands: NONE")
    print("V: Toggle overhead view")
    print("=======================================\n")

    with Simulation(
        workstation=rig,
        planner_factory=PickPlacePlanner,
    ) as sim:

        # Initialize the right arm above the object.
        # This pose was calculated for the simulated
        # shoulder-mounted RB5 configuration only.

        sim.backend.ready_poses[1] = [-117.1239495, 12.7591125, 111.9138672, 55.3270203, -27.1239495, 0.0]

        # Validate the new initial configuration.
        sim.reset()

        home = sim.observe()["leader_positions"]

        model = sim.model

        # Stable data object for our reusable viewer.
        display = mj.MjData(model)

        display.qpos[:] = sim.data.qpos

        mj.mj_forward(model, display)

        # Resolve movable object identifiers.
        cargo = model.body_mocapid[
            model.body("cargo").id
        ]

        marker = model.body_mocapid[
            model.body("pickup").id
        ]

        if cargo < 0 or marker < 0:
            raise RuntimeError("Missing virtual object bodies.")

        cube = PICK.copy()

        held = False

        goal = PICK + LIFT + OFFSET

        # Define the manipulation sequence.
        stages = [
            ("APPROACH", PICK),
            ("LIFT", PICK + LIFT),
            ("TRANSPORT", PLACE + LIFT),
            ("LOWER", PLACE),
            ("RETREAT", PLACE + LIFT),
        ]

        # ----------------------------------------------------
        # OPEN EXISTING MUJOCO VIEWER
        # ----------------------------------------------------

        with SimulationViewer(
            model,
            display,
            camera_callback=camera,
            top_camera_callback=lambda cam: camera(
                cam,
                True,
            ),
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:

            for stage, destination in stages:

                print(f"\n===== {stage} =====", flush=True)

                start = goal.copy()

                # Each stage contains 80 motion intervals
                # followed by settling intervals.

                for i in range(91):

                    if not viewer.is_running():
                        return

                    tick = time.monotonic()

                    # ----------------------------------------
                    # SMOOTH CARTESIAN INTERPOLATION
                    # ----------------------------------------

                    u = min(i / 80, 1.0)

                    # Cubic smoothstep interpolation.
                    blend = u * u * (3.0 - 2.0 * u)

                    goal = (
                        start
                        + (destination + OFFSET - start)
                        * blend
                    )

                    # ----------------------------------------
                    # EXISTING SIMULATION CONTROLLER
                    # ----------------------------------------

                    result = sim.step(
                        home,
                        clutches=(False, True),
                    )

                    if not result["accepted"]:
                        print("Motion rejected:", result["reason"])
                        print("Last accepted state preserved.")
                        return

                    obs = result["observation"]

                    # Right RB5 flange position.
                    tip = obs["follower_endpoints"][1]

                    # Virtual grasp center.
                    point = tip - OFFSET

                    # ----------------------------------------
                    # VIRTUAL GRASP
                    # ----------------------------------------

                    if held:

                        # The object follows the actual
                        # accepted simulated endpoint.
                        cube = point.copy()

                        # Prevent substantial penetration
                        # through the tabletop.
                        if cube[2] < PICK[2] - 0.0001:
                            print("Cube would enter tabletop.")
                            return

                    # ----------------------------------------
                    # UPDATE VISUALIZATION
                    # ----------------------------------------

                    with viewer.lock():

                        display.qpos[:] = sim.data.qpos

                        display.time = sim.data.time

                        display.mocap_pos[cargo] = cube

                        display.mocap_pos[marker] = tip

                        mj.mj_forward(
                            model,
                            display,
                        )

                    viewer.sync()

                    # Maintain the simulation control period.
                    elapsed = time.monotonic() - tick

                    time.sleep(
                        max(0.0, sim.dt - elapsed)
                    )

                # --------------------------------------------
                # VERIFY COMPLETED MOVEMENT
                # --------------------------------------------

                error = np.linalg.norm(
                    point - destination
                )

                print(
                    f"Endpoint error: {error * 1000:.3f} mm"
                )

                print(
                    "Cube XYZ (mm):",
                    (cube * 1000).round(2),
                )

                if not np.isfinite(error) or error > TOLERANCE:
                    print("Target tolerance exceeded.")
                    return

                # Attach only after successful approach.
                if stage == "APPROACH":

                    held = True

                    print("OBJECT ATTACHED")

                # Release only after successful placement.
                elif stage == "LOWER":

                    held = False

                    cube[2] = PICK[2]

                    print("OBJECT RELEASED")

            # ------------------------------------------------
            # FINAL EXPERIMENT RESULTS
            # ------------------------------------------------

            placement_error = np.linalg.norm(
                cube - PLACE
            )

            print("\n===== EXPERIMENT RESULTS =====")

            print(
                "Initial position (mm):",
                PICK * 1000,
            )

            print(
                "Final position (mm):",
                (cube * 1000).round(3),
            )

            print(
                f"Placement error: "
                f"{placement_error * 1000:.3f} mm"
            )

            print(
                "Result:",
                "SUCCESS"
                if placement_error <= TOLERANCE
                else "FAILED",
            )

            print("==============================")

            # Keep the final scene visible for inspection.
            while viewer.is_running():

                viewer.sync()

                time.sleep(0.03)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nExperiment stopped.")
