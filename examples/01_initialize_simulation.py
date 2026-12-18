"""Example 01: Initialize and inspect the DASL RB5 simulation."""

from dasl_rb5_sim.core.run import run_cli

import numpy as np

from dasl_rb5_sim.core.engine import Simulation


def main():
    # Initialize the four-arm environment.
    sim = Simulation()

    # Retrieve the current robot state.
    observation = sim.observe()

    print("\n===== DASL RB5 SIMULATION =====")

    print("Total joints:", sim.model.njnt)
    print("Control period:", sim.dt, "seconds")
    print("Control frequency:", 1 / sim.dt, "Hz")

    print("\n===== LEADER POSITIONS (DEG) =====")
    print(np.degrees(observation["leader_positions"]).round(3))

    print("\n===== FOLLOWER POSITIONS (DEG) =====")
    print(np.degrees(observation["follower_positions"]).round(3))

    print("\n===== FOLLOWER ENDPOINTS (MM) =====")
    print((observation["follower_endpoints"] * 1000).round(3))

    # Confirm the expected robot configuration.
    assert sim.model.njnt == 26
    assert observation["leader_positions"].shape == (2, 7)
    assert observation["follower_positions"].shape == (2, 6)
    assert observation["follower_endpoints"].shape == (2, 3)

    # Confirm that reset reproduces the initial configuration.
    sim.reset()

    reset_observation = sim.observe()

    for key in (
        "leader_positions",
        "follower_positions",
        "follower_endpoints",
    ):
        np.testing.assert_allclose(
            observation[key],
            reset_observation[key],
            atol=1e-9,
            rtol=0,
        )

    print("\nSimulation initialization: PASS")
    print("Observation dimensions: PASS")
    print("Reset reproducibility: PASS")


if __name__ == "__main__":
    run_cli(main)
