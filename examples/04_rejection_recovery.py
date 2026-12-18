"""Validate command rejection and subsequent recovery.

Project: Dasl-RB5-Sim
Author: Timothy Zinwota

Simulation only. No physical hardware commands.
"""

from dasl_rb5_sim.core.run import run_cli

from unittest.mock import patch

import numpy as np

from dasl_rb5_sim.core.engine import Simulation


def compare_states(before, after):
    """Verify that observable robot state is unchanged."""

    for key in (
        "leader_positions",
        "follower_positions",
        "follower_endpoints",
    ):
        np.testing.assert_allclose(
            before[key],
            after[key],
            atol=1e-10,
            rtol=0,
        )

    np.testing.assert_allclose(
        before["time"],
        after["time"],
        atol=1e-12,
        rtol=0,
    )


def main():
    sim = Simulation()

    # ============================================
    # TEST 1: Reject an invalid leader command.
    # ============================================

    initial = sim.observe()

    invalid = initial["leader_positions"].copy()

    # Deliberately request an impossible shoulder angle.
    invalid[0, 0] = np.deg2rad(250)

    result = sim.step(invalid)

    assert not result["accepted"]
    assert "limit" in result["reason"].lower()

    print("\n===== INVALID LEADER COMMAND =====")
    print("Reason:", result["reason"])
    print("Rejection: PASS")

    # ============================================
    # TEST 2: Preserve previously accepted state.
    # ============================================

    compare_states(initial, sim.observe())

    print("State preservation: PASS")
    print("Simulation time preservation: PASS")

    # ============================================
    # TEST 3: Recover without calling reset().
    # ============================================

    valid = initial["leader_positions"].copy()

    valid[0, 3] -= np.deg2rad(5)

    for _ in range(50):
        result = sim.step(valid)

        assert result["accepted"], result["reason"]

    recovered = sim.observe()

    displacement = np.linalg.norm(
        recovered["follower_endpoints"][0]
        - initial["follower_endpoints"][0]
    ) * 1000

    assert displacement > 0.1

    print("\n===== RECOVERY WITHOUT RESET =====")
    print(f"Left follower: {displacement:.3f} mm")
    print("Recovery: PASS")

    # ============================================
    # TEST 4: Force a clearance rejection.
    # ============================================

    sim.reset()

    reference = Simulation()

    initial = sim.observe()

    target = initial["leader_positions"].copy()
    target[0, 3] -= np.deg2rad(5)

    # Inject a synthetic 10 mm clearance measurement.
    # The production collision threshold remains unchanged.
    with patch(
        "dasl_rb5_sim.core.engine.mj.mj_geomDistance",
        return_value=0.010,
    ):
        result = sim.step(target)

    assert not result["accepted"]
    assert "clearance" in result["reason"].lower()

    compare_states(initial, sim.observe())

    print("\n===== FORCED CLEARANCE VIOLATION =====")
    print("Reason:", result["reason"])
    print("Clearance rejection: PASS")
    print("State preservation: PASS")

    # ============================================
    # TEST 5: Compare recovery against a clean
    # reference simulation.
    # ============================================

    for _ in range(50):
        recovered_result = sim.step(target)
        reference_result = reference.step(target)

        assert recovered_result["accepted"]
        assert reference_result["accepted"]

        compare_states(
            reference_result["observation"],
            recovered_result["observation"],
        )

    print("\n===== CONTROLLER RECOVERY =====")
    print("Reference trajectory comparison: PASS")
    print("Recovery without reset: PASS")

    print("\n===================================")
    print("DASL RB5 REJECTION VALIDATION")
    print("All five tests passed.")
    print("===================================")


if __name__ == "__main__":
    run_cli(main)
