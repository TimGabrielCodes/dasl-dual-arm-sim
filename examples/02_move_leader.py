"""Example 02: Move one leader and inspect follower behavior."""

from dasl_rb5_sim.core.run import run_cli

import numpy as np

from dasl_rb5_sim.core.engine import Simulation


def main():
    sim = Simulation()

    initial = sim.observe()

    # Copy the initial leader positions.
    targets = initial["leader_positions"].copy()

    # Move only the left elbow by negative five degrees.
    targets[0, 3] -= np.deg2rad(5.0)

    minimum_clearance = float("inf")

    print("\n===== DASL RB5 MOTION TEST =====")
    print("Command: Left elbow -5 degrees")
    print("Right leader: Stationary")

    # Execute 50 control intervals.
    for frame in range(50):
        result = sim.step(targets)

        if not result["accepted"]:
            raise RuntimeError(
                f"Frame {frame}: {result['reason']}"
            )

        minimum_clearance = min(
            minimum_clearance,
            result["minimum_clearance"],
        )

    final = sim.observe()

    # Calculate endpoint displacement in millimeters.
    displacement = (
        final["follower_endpoints"]
        - initial["follower_endpoints"]
    ) * 1000

    travel = np.linalg.norm(displacement, axis=1)

    print("\n===== RESULTS =====")
    print("Simulation time:", round(final["time"], 3), "s")

    print(
        "Left elbow:",
        round(np.degrees(final["leader_positions"][0, 3]), 3),
        "deg",
    )

    print("Left follower displacement:", travel[0].round(3), "mm")
    print("Right follower displacement:", travel[1].round(3), "mm")

    print(
        "Minimum clearance:",
        round(minimum_clearance * 1000, 3),
        "mm",
    )

    # Verify the commanded elbow angle.
    np.testing.assert_allclose(
        final["leader_positions"][0, 3],
        np.deg2rad(-50),
        atol=1e-8,
    )

    # Verify that the right leader remained unchanged.
    np.testing.assert_allclose(
        final["leader_positions"][1],
        initial["leader_positions"][1],
        atol=1e-8,
    )

    # Confirm that the corresponding follower responded.
    assert travel[0] > 0.1, "Left follower did not respond."

    # Check independent follower behavior.
    assert travel[1] < 0.1, "Right follower unexpectedly moved."

    assert minimum_clearance >= 0.05

    print("\nLeader motion: PASS")
    print("Follower response: PASS")
    print("Channel independence: PASS")
    print("Sampled clearance: PASS")


if __name__ == "__main__":
    run_cli(main)
