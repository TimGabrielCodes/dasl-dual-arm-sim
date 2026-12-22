"""DASL-RB5-Sim Cartesian trajectory experiment.

Demonstrates how engineers can record and visualize
simulated RB5 endpoint trajectories.
"""

from dasl_rb5_sim.core.run import run_cli, current_run

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.visualization.trajectory import plot_paths


def main():
    duration = 5.0
    samples = []

    print("\n===== DASL RB5 CARTESIAN TRAJECTORY =====")
    print("Duration: 5 seconds")
    print("Hardware commands: NONE")
    print("=========================================\n")

    with Simulation(viewer=True) as sim:

        # Start from the validated home configuration.
        observation = sim.observe()
        home = observation["leader_positions"].copy()

        samples.append(
            observation["follower_endpoints"].copy()
        )

        steps = round(duration / sim.dt)

        for frame in range(1, steps + 1):

            if not sim.is_running():
                print("Viewer closed early.")
                break

            start = time.monotonic()

            # Generate smooth virtual leader commands.
            phase = 2 * np.pi * frame / steps

            targets = home.copy()

            elbow = np.deg2rad(5) * np.sin(phase)
            shoulder = np.deg2rad(3) * (1 - np.cos(phase))

            # Left leader.
            targets[0, 3] += elbow
            targets[0, 0] += shoulder

            # Right leader.
            targets[1, 3] -= elbow
            targets[1, 0] -= shoulder

            # Use the existing simulation engine.
            result = sim.step(targets)

            if not result["accepted"]:
                print("Command rejected:", result["reason"])
                break

            observation = result["observation"]

            # Record actual accepted follower endpoints.
            samples.append(
                observation["follower_endpoints"].copy()
            )

            elapsed = time.monotonic() - start

            time.sleep(
                max(0.0, sim.dt - elapsed)
            )

    if len(samples) < 2:
        print("Insufficient trajectory samples.")
        return

    trajectory = np.asarray(samples)

    # Calculate total distance travelled by each endpoint.
    increments = np.diff(trajectory, axis=0)

    lengths = (
        np.linalg.norm(increments, axis=2).sum(axis=0)
        * 1000
    )

    # Calculate maximum displacement from the initial pose.
    displacements = (
        np.linalg.norm(
            trajectory - trajectory[0],
            axis=2,
        ).max(axis=0)
        * 1000
    )

    print("\n===== TRAJECTORY RESULTS =====")
    print(f"Recorded samples: {len(samples)}")
    print(f"Left path length: {lengths[0]:.3f} mm")
    print(f"Right path length: {lengths[1]:.3f} mm")
    print(f"Left maximum displacement: {displacements[0]:.3f} mm")
    print(f"Right maximum displacement: {displacements[1]:.3f} mm")

    # Create the output directory.
    output = (current_run().directory / "trajectories")
    output.mkdir(parents=True, exist_ok=True)

    # Preserve the original three-dimensional measurements.
    np.save(
        output / "follower_endpoints.npy",
        trajectory,
    )

    # Generate the Cartesian visualization.
    fig = plot_paths(trajectory, plane="auto")

    fig.savefig(
        output / "cartesian_trajectory.png",
        dpi=300,
        bbox_inches="tight",
    )

    print("\nTrajectory data saved.")
    print("Figure saved.")
    print("Output directory:", output)

    plt.show()


if __name__ == "__main__":
    run_cli(main)
