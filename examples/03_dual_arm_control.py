"""Validate independent and simultaneous RB5 follower control.

Author: Timothy Zinwota
Project: Dasl-RB5-Sim

Simulation only. No physical hardware commands.
"""

from dasl_rb5_sim.core.run import run_cli

import numpy as np

from dasl_rb5_sim.core.engine import Simulation


def run_experiment(sim, name, left, right, clutches, expected):
    """Run one second of simulated leader motion."""

    sim.reset()

    initial = sim.observe()

    targets = initial["leader_positions"].copy()

    # Apply independent elbow commands in radians.
    targets[0, 3] += np.deg2rad(left)
    targets[1, 3] += np.deg2rad(right)

    maximum_travel = np.zeros(2)
    minimum_clearance = float("inf")

    steps = round(1.0 / sim.dt)

    for frame in range(steps):
        result = sim.step(targets, clutches=clutches)

        if not result["accepted"]:
            raise RuntimeError(
                f"{name} | Frame {frame} | {result['reason']}"
            )

        observation = result["observation"]

        # Measure displacement from the starting endpoints.
        displacement = (
            observation["follower_endpoints"]
            - initial["follower_endpoints"]
        ) * 1000

        travel = np.linalg.norm(displacement, axis=1)

        # Retain maximum excursion across every sampled frame.
        maximum_travel = np.maximum(maximum_travel, travel)

        minimum_clearance = min(
            minimum_clearance,
            result["minimum_clearance"] * 1000,
        )

    print(f"\n===== {name} =====")
    print(f"Left follower:  {maximum_travel[0]:.3f} mm")
    print(f"Right follower: {maximum_travel[1]:.3f} mm")
    print(f"Min clearance:  {minimum_clearance:.3f} mm")

    # Verify both leaders reached their requested positions.
    np.testing.assert_allclose(
        observation["leader_positions"],
        targets,
        atol=1e-8,
        rtol=0,
    )

    # Check expected follower behavior.
    for index, should_move in enumerate(expected):
        side = ("Left", "Right")[index]

        if should_move:
            assert maximum_travel[index] > 0.1, (
                f"{side} follower did not respond."
            )
        else:
            assert maximum_travel[index] < 0.1, (
                f"{side} follower moved unexpectedly."
            )

    assert minimum_clearance >= 50.0

    print("Result: PASS")


def main():
    sim = Simulation()

    experiments = [
        (
            "LEFT ARM ONLY",
            -5,
            0,
            (True, True),
            (True, False),
        ),
        (
            "RIGHT ARM ONLY",
            0,
            -5,
            (True, True),
            (False, True),
        ),
        (
            "SIMULTANEOUS MOTION",
            -5,
            -5,
            (True, True),
            (True, True),
        ),
        (
            "LEFT CLUTCH RELEASED",
            -5,
            -5,
            (False, True),
            (False, True),
        ),
    ]

    for experiment in experiments:
        run_experiment(sim, *experiment)

    print("\n===================================")
    print("DASL RB5 SIMULATION VALIDATION")
    print("All four experiments passed.")
    print("===================================")


if __name__ == "__main__":
    run_cli(main)
