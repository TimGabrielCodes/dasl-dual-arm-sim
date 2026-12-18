"""Validate workstation clearance rejection and recovery."""

from dasl_rb5_sim.core.run import run_cli

from unittest.mock import patch

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def main():

    rig = SideBySide()

    with (
        Simulation(workstation=rig) as sim,
        Simulation(workstation=rig) as reference,
    ):

        monitor = sim.workstation_monitor

        print("\n===== WORKSTATION MONITOR =====")
        print("Geometry pairs:", len(monitor.pairs))
        print("Threshold:", monitor.limit * 1000, "mm")

        distance, link, obstacle = monitor.nearest(sim.data)

        print("Minimum clearance:", round(distance * 1000, 3), "mm")
        print("Closest link:", link)
        print("Closest obstacle:", obstacle)

        assert len(monitor.pairs) == 228
        assert distance >= monitor.limit

        print("Initialization: PASS")

        initial = sim.observe()
        target = initial["leader_positions"].copy()

        target[0, 3] -= np.deg2rad(5)

        # Simulate an obstacle 10 mm away from a moving link.
        with patch.object(
            monitor,
            "nearest",
            return_value=(
                0.010,
                "left_link3",
                "center_rail_0",
            ),
        ):
            result = sim.step(target)

        print("\n===== FORCED WORKSTATION VIOLATION =====")
        print(result["reason"])

        assert not result["accepted"]
        assert "Workstation clearance" in result["reason"]

        current = sim.observe()

        for key in (
            "leader_positions",
            "follower_positions",
            "follower_endpoints",
        ):
            np.testing.assert_array_equal(
                initial[key],
                current[key],
            )

        assert initial["time"] == current["time"]

        print("Rejection: PASS")
        print("State preservation: PASS")
        print("Simulation time preservation: PASS")

        # Compare recovery with an untouched reference simulation.
        print("\n===== CONTROLLER RECOVERY =====")

        for _ in range(50):
            recovered = sim.step(target)
            expected = reference.step(target)

            assert recovered["accepted"], recovered["reason"]
            assert expected["accepted"], expected["reason"]

            for key in (
                "leader_positions",
                "follower_positions",
                "follower_endpoints",
                "time",
            ):
                np.testing.assert_allclose(
                    recovered["observation"][key],
                    expected["observation"][key],
                    atol=1e-10,
                    rtol=0,
                )

        print("Reference trajectory comparison: PASS")
        print("Recovery without reset: PASS")

        # Test rejection of an invalid initial configuration
        # using a threshold larger than the measured clearance.
        print("\n===== INITIAL CLEARANCE VALIDATION =====")

        try:
            Simulation(
                workstation=rig,
                workstation_clearance=0.100,
            )
        except ValueError as error:
            assert "Workstation clearance" in str(error)
            print(error)
            print("Invalid initial clearance rejection: PASS")
        else:
            raise AssertionError(
                "Expected initial clearance rejection."
            )

        print("\nAll workstation recovery tests passed.")


if __name__ == "__main__":
    run_cli(main)
