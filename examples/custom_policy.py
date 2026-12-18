"""Run a coordinated leader policy without Gradio."""

import argparse
import time

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import current_run, run_cli
from dasl_rb5_sim.policies import Action, policy_step
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true",
    )

    args = parser.parse_args()

    with Simulation(
        workstation=SideBySide(),
        viewer=args.viewer,
    ) as sim:

        initial = sim.observe()

        home = initial["leader_positions"]

        steps = round(4 / sim.dt)

        # Researcher-defined control policy.
        def policy(obs):

            # Both elbows bend and return over four seconds.
            phase = (
                (obs["time"] + obs["dt"])
                / (steps * obs["dt"])
            )

            targets = home.copy()

            targets[:, 3] -= (
                np.deg2rad(10)
                * np.sin(np.pi * phase) ** 2
            )

            return Action(targets)

        # Record accepted simulation observations.
        times = [initial["time"]]
        tips = [initial["follower_endpoints"]]

        start = time.monotonic()

        for i in range(steps):

            if not sim.is_running():
                break

            result = policy_step(sim, policy)

            if not result["accepted"]:
                print("Held", result["reason"])
                break

            obs = result["observation"]

            times.append(obs["time"])
            tips.append(obs["follower_endpoints"])

            # Synchronize visualization with simulation time.
            if args.viewer:
                time.sleep(
                    max(
                        0,
                        start + times[-1] - time.monotonic(),
                    )
                )

    # Calculate total Cartesian distance traveled.
    travel = np.linalg.norm(
        np.diff(tips, axis=0),
        axis=2,
    ).sum(axis=0)

    print("Accepted steps", len(times) - 1, "of", steps)

    print(
        "Left and right travel (mm)",
        np.round(1000 * travel, 3),
    )

    # Save results with the experiment name and date.
    out = current_run().file(
        "trajectories",
        "policy",
        ".npz",
    )

    np.savez_compressed(
        out,
        time_s=times,
        endpoints_m=tips,
    )

    print("Saved", out)


if __name__ == "__main__":
    run_cli(main)
