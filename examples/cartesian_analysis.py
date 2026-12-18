"""DASL RB5 Cartesian motion analysis.

Supports automatic movement and Gradio-controlled experiments.
"""

from dasl_rb5_sim.core.run import run_cli, current_run

import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide
from dasl_rb5_sim.visualization.cartesian import plot_cartesian


class RecordingSimulation(Simulation):
    """Record accepted simulation positions for analysis."""

    def __init__(self, **kwargs):
        self.samples = []
        self.leader_samples = []
        self.timestamps = []
        self.errors = []

        super().__init__(**kwargs)

    def record(self):
        """Capture endpoint coordinates and verify kinematics."""

        observation = self.observe()

        actual = observation["follower_endpoints"].copy()

        expected = []

        for arm in self.arms:

            # Analytical RB5 forward kinematics.
            local = arm.robot.tcp(arm.q)[0] / 1000

            # Transform into the workstation world frame.
            world = self.workstation.to_world(
                arm.side,
                local,
            )

            expected.append(world)

        expected = np.asarray(expected)

        error_mm = np.linalg.norm(
            actual - expected,
            axis=1,
        ) * 1000

        self.errors.append(error_mm)
        self.samples.append(actual)

        # Record both RB-Y1 wrist centers in world coordinates.
        # Use the same accepted simulation frame as the followers.
        leader_positions = np.array([
            self.data.body(arm.wrist).xpos.copy()
            for arm in self.arms
        ])

        self.leader_samples.append(leader_positions)
        self.timestamps.append(observation["time"])

    def reset(self):
        """Begin a fresh recording after each reset."""

        super().reset()

        self.samples.clear()
        self.leader_samples.clear()
        self.timestamps.clear()
        self.errors.clear()

        self.record()

    def step(self, *args, **kwargs):
        """Record only successfully accepted configurations."""

        result = super().step(*args, **kwargs)

        if result["accepted"]:
            self.record()

        return result


def automatic_motion(sim):
    """Generate a smooth multi-joint movement."""

    home = sim.observe()["leader_positions"].copy()

    duration = 8.0
    steps = round(duration / sim.dt)

    for frame in range(1, steps + 1):

        if not sim.is_running():
            break

        start = time.monotonic()

        phase = 2 * np.pi * frame / steps

        targets = home.copy()

        # Small coordinated shoulder and elbow movements.
        elbow = np.deg2rad(5) * np.sin(phase)

        shoulder = (
            np.deg2rad(2)
            * (1 - np.cos(phase))
        )

        roll = np.deg2rad(2) * np.sin(2 * phase)

        # Left virtual leader.
        targets[0, 3] += elbow
        targets[0, 0] += shoulder
        targets[0, 1] += roll

        # Right virtual leader.
        targets[1, 3] += elbow
        targets[1, 0] += shoulder
        targets[1, 1] -= roll

        result = sim.step(targets)

        if not result["accepted"]:
            print("Motion rejected:", result["reason"])
            print("Preserving accepted trajectory.")
            break

        elapsed = time.monotonic() - start

        time.sleep(max(0, sim.dt - elapsed))


def analyze(samples, timestamps, errors):
    """Report Cartesian motion statistics."""

    xyz = np.asarray(samples) * 1000
    errors = np.asarray(errors)

    print("\n===== CARTESIAN ANALYSIS =====")
    print("Samples:", len(samples))
    print(f"Duration: {timestamps[-1]:.3f} seconds")

    for k, name in enumerate(("LEFT", "RIGHT")):

        path = xyz[:, k]

        increments = np.diff(path, axis=0)

        length = np.linalg.norm(
            increments,
            axis=1,
        ).sum()

        displacement = np.linalg.norm(
            path[-1] - path[0]
        )

        excursion = np.linalg.norm(
            path - path[0],
            axis=1,
        ).max()

        print(f"\n===== {name} FOLLOWER =====")
        print("Initial XYZ (mm):", path[0].round(3))
        print("Final XYZ (mm):", path[-1].round(3))

        print(f"Path length: {length:.3f} mm")
        print(f"Net displacement: {displacement:.3f} mm")
        print(f"Maximum excursion: {excursion:.3f} mm")

        print("\nCartesian range:")

        for axis, values in zip("XYZ", path.T):
            print(
                f"{axis}: "
                f"{values.min():.3f} to "
                f"{values.max():.3f} mm"
            )

        print(
            f"Maximum FK error: "
            f"{errors[:, k].max():.8f} mm"
        )

    print("\n===== KINEMATIC VALIDATION =====")

    if np.isfinite(errors).all() and errors.max() < 0.01:
        print("MuJoCo / analytical FK agreement: PASS")
    else:
        print("MuJoCo / analytical FK agreement: REVIEW")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manual",
        action="store_true",
        help="Record movement from the Gradio interface.",
    )

    args = parser.parse_args()

    print("\n===== DASL CARTESIAN MOTION =====")
    print("Mode:", "Gradio" if args.manual else "Automatic")
    print("Hardware commands: NONE")

    with RecordingSimulation(
        viewer=True,
        workstation=SideBySide(),
        workstation_clearance=0.020,
    ) as sim:

        if args.manual:
            from dasl_rb5_sim.interfaces.workstation_gradio import (
                GradioInterface,
            )

            GradioInterface(sim).run()

        else:
            automatic_motion(sim)

        samples = np.asarray(sim.samples)
        leader_samples = np.asarray(sim.leader_samples)
        timestamps = np.asarray(sim.timestamps)
        errors = np.asarray(sim.errors)

    if len(samples) < 2:
        print("Insufficient samples for visualization.")
        return

    analyze(samples, timestamps, errors)

    # Preserve each experiment separately.
    output = current_run().directory / "trajectories"

    output.mkdir(parents=True, exist_ok=True)

    # Save full-resolution numerical measurements.
    np.savez(
        output / "trajectory.npz",
        time_s=timestamps,
        endpoints_m=samples,
        leader_wrists_m=leader_samples,
        fk_errors_mm=errors,
    )

    # Export a spreadsheet-compatible CSV.
    table = np.column_stack([
        timestamps,
        samples.reshape(len(samples), 6) * 1000,
        leader_samples.reshape(len(samples), 6) * 1000,
    ])

    np.savetxt(
        output / "trajectory.csv",
        table,
        delimiter=",",
        header=(
            "time_s,left_x_mm,left_y_mm,left_z_mm,"
            "right_x_mm,right_y_mm,right_z_mm,"
            "leader_left_x_mm,leader_left_y_mm,leader_left_z_mm,"
            "leader_right_x_mm,leader_right_y_mm,leader_right_z_mm"
        ),
        comments="",
    )

    # Generate all ten Cartesian projections.
    fig = plot_cartesian(
        samples,
        leader_samples=leader_samples,
    )

    fig.savefig(
        output / "cartesian_analysis.png",
        dpi=300,
        bbox_inches="tight",
    )

    print("\nResults saved to:", output)

    plt.show()


if __name__ == "__main__":
    run_cli(main)
