"""Validate independent dual-arm workstation teleoperation.

Simulation only. No physical robot commands are issued.
"""

from dasl_rb5_sim.core.run import run_cli

import time

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def run_experiment(sim, title, offsets, clutches):
    """Execute a small elbow movement and measure both channels."""

    sim.reset()

    initial = sim.observe()
    home = initial["leader_positions"].copy()
    endpoints = initial["follower_endpoints"].copy()

    wrists = np.array([
        sim.data.body(arm.wrist).xpos.copy()
        for arm in sim.arms
    ])

    minimum = float("inf")

    print(f"\n===== {title} =====")

    duration = 3.0
    steps = round(duration / sim.dt)

    for frame in range(1, steps + 1):
        if not sim.is_running():
            return False

        start = time.monotonic()

        # Smoothly approach the commanded elbow displacement.
        progress = 0.5 * (
            1 - np.cos(np.pi * frame / steps)
        )

        targets = home.copy()

        for k in range(2):
            targets[k, 3] += (
                np.deg2rad(offsets[k]) * progress
            )

        result = sim.step(
            targets,
            clutches=clutches,
        )

        if not result["accepted"]:
            raise RuntimeError(result["reason"])

        minimum = min(
            minimum,
            result["minimum_clearance"],
        )

        elapsed = time.monotonic() - start

        time.sleep(max(0.0, sim.dt - elapsed))

    final = sim.observe()

    follower_delta = (
        final["follower_endpoints"] - endpoints
    ) * 1000

    final_wrists = np.array([
        sim.data.body(arm.wrist).xpos.copy()
        for arm in sim.arms
    ])

    leader_delta = (final_wrists - wrists) * 1000

    for k, side in enumerate(("Left", "Right")):
        distance = np.linalg.norm(follower_delta[k])

        print(f"\n{side} leader XYZ (mm):")
        print(leader_delta[k].round(3))

        print(f"{side} follower XYZ (mm):")
        print(follower_delta[k].round(3))

        print(f"Follower displacement: {distance:.3f} mm")

        should_move = offsets[k] != 0 and clutches[k]

        if should_move:
            assert distance > 0.1, (
                f"{side} follower did not respond."
            )

            leader_distance = np.linalg.norm(
                leader_delta[k]
            )

            assert leader_distance > 0.1

            alignment = np.dot(
                leader_delta[k],
                follower_delta[k],
            ) / (leader_distance * distance)

            print(f"Direction alignment: {alignment:.4f}")

            if alignment < 0.90:
                raise AssertionError(
                    f"{side} movement direction requires review."
                )

        else:
            assert distance < 0.1, (
                f"{side} follower moved unexpectedly."
            )

    print(f"\nMinimum inter-arm clearance: {minimum * 1000:.3f} mm")
    print("Experiment: PASS")

    return True


def main():
    workstation = SideBySide()

    print("\n===== DASL WORKSTATION TELEOPERATION =====")
    print("Hardware commands: NONE")
    print("Camera toggle: V")


    experiments = [
        (
            "LEFT ARM ONLY",
            (-5, 0),
            (True, True),
        ),
        (
            "RIGHT ARM ONLY",
            (0, -5),
            (True, True),
        ),
        (
            "SIMULTANEOUS MOVEMENT",
            (-5, -5),
            (True, True),
        ),
        (
            "LEFT CLUTCH RELEASED",
            (-5, -5),
            (False, True),
        ),
        (
            "RIGHT CLUTCH RELEASED",
            (-5, -5),
            (True, False),
        ),
    ]

    with Simulation(
        viewer=True,
        workstation=workstation,
    ) as sim:

        monitor = sim.workstation_monitor

        if monitor is not None:
            print("Workstation monitoring: ENABLED")
            print("Workstation geometry pairs:", len(monitor.pairs))
            print(
                f"Workstation threshold: {monitor.limit * 1000:.1f} mm"
            )
        else:
            print("Workstation monitoring: DISABLED")

        for title, offsets, clutches in experiments:
            if not run_experiment(
                sim,
                title,
                offsets,
                clutches,
            ):
                return

            time.sleep(0.5)

        sim.reset()

        print("\nAll five motion experiments passed.")
        print("Close the viewer to exit.")

        while sim.is_running():
            sim.render()
            time.sleep(sim.dt)


if __name__ == "__main__":
    try:
        run_cli(main)
    except KeyboardInterrupt:
        print("Simulation interrupted.")
