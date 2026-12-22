"""DASL-RB5-Sim custom Cartesian planner example.

This example demonstrates how researchers can introduce
custom Cartesian planning algorithms without modifying
the simulation engine.

Both virtual leaders perform identical elbow movements.

Default mode:
    Both followers track their respective leaders.

Custom mode:
    The left follower holds its position.
    The right follower tracks its leader.

All existing motion restrictions, joint limits and
collision validation remain enabled.

Simulation only. No hardware commands.
"""

import argparse
import time

import numpy as np

from dasl_rb5_sim import Simulation

from dasl_rb5_sim.analysis.cartesian import (
    cartesian_metrics,
)

from dasl_rb5_sim.core.run import (
    current_run,
    run_cli,
)

from dasl_rb5_sim.planners import PlannerInput

from dasl_rb5_sim.scenes.side_by_side import SideBySide


# ============================================================
# 1. RESEARCHER-DEFINED PLANNER
# ============================================================

class CustomPlanner:
    """Independent Cartesian planning behavior for each arm."""

    def __init__(self, side: str):
        """Initialize the planner for one follower."""

        self.side = side

    def plan(self, state: PlannerInput) -> np.ndarray:
        """Calculate the next desired Cartesian position.

        Available observations:

            state.side
                Left or right follower.

            state.dt_s
                Simulation control period in seconds.

            state.current_m
                Current Cartesian position in meters.

            state.goal_m
                Desired Cartesian position in meters.

            state.joints_rad
                Six follower joint angles in radians.

        Return:
            A NumPy array containing [x, y, z] in meters.

        Coordinates are expressed in the local RB5 base frame.
        """

        # ----------------------------------------------------
        # Replace this section with your research algorithm.
        # ----------------------------------------------------

        if self.side == "left":
            return state.current_m.copy()

        return state.goal_m.copy()


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Display the MuJoCo workstation.",
    )

    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Use the original DASL controller.",
    )

    args = parser.parse_args()

    mode = "baseline" if args.baseline else "custom"

    print("\n===== DASL CUSTOM PLANNER =====")
    print("Planner mode:", mode)
    print("Duration: 4 seconds")
    print("Hardware commands: NONE")
    print("===============================\n")


    # ========================================================
    # 3. INITIALIZE THE SIMULATION
    # ========================================================

    with Simulation(
        workstation=SideBySide(),
        planner_factory=(
            None if args.baseline else CustomPlanner
        ),
        viewer=args.viewer,
    ) as sim:

        initial = sim.observe()

        home = initial["leader_positions"]

        tips = [
            initial["follower_endpoints"]
        ]

        times = [
            initial["time"]
        ]

        steps = round(4 / sim.dt)

        start = time.monotonic()


        # ====================================================
        # 4. GENERATE IDENTICAL LEADER MOVEMENTS
        # ====================================================

        for i in range(1, steps + 1):

            if not sim.is_running():
                raise SystemExit(
                    "Viewer closed before completion"
                )

            q = home.copy()

            # Smoothly bend both elbows by ten degrees
            # and return to the initial configuration.
            q[:, 3] -= (
                np.deg2rad(10)
                * np.sin(np.pi * i / steps) ** 2
            )

            # Both clutches remain engaged.
            result = sim.step(
                q,
                clutches=(True, True),
            )

            if not result["accepted"]:
                raise SystemExit(
                    f"Step {i} rejected: "
                    f"{result['reason']}"
                )

            obs = result["observation"]

            tips.append(
                obs["follower_endpoints"]
            )

            times.append(
                obs["time"]
            )

            # Maintain real-time visualization.
            if args.viewer:

                time.sleep(
                    max(
                        0,
                        start
                        + i * sim.dt
                        - time.monotonic(),
                    )
                )


    # ========================================================
    # 5. ANALYZE THE RESULTING TRAJECTORIES
    # ========================================================

    metrics = cartesian_metrics(tips)

    print("\n===== EXPERIMENT RESULTS =====")

    print(
        "Left and right travel (mm):",
        metrics["length_mm"].round(3),
    )

    print(
        "Peak excursion (mm):",
        metrics["excursion_mm"].round(3),
    )


    # ========================================================
    # 6. SAVE THE EXPERIMENT
    # ========================================================

    out = current_run().file(
        "trajectories",
        "custom_planner",
        ".npz",
    )

    np.savez_compressed(
        out,
        mode=mode,
        time_s=times,
        endpoints_m=tips,
        **metrics,
    )

    print("Saved:", out)


if __name__ == "__main__":
    run_cli(main)
