"""Compare RB5 Jacobians using identical dual-leader commands."""

import argparse
import time

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import current_run, run_cli
from dasl_rb5_sim.kinematics import DefaultKinematics
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class CentralDifference(DefaultKinematics):
    """Keep the default FK, shoulder margin and inverse solver."""

    def jacobian(self, q, h_deg=1e-4):
        """Calculate the Jacobian using central differences."""

        _, rotation = self.tcp(q)

        jac = np.empty((6, 6))
        span = 2 * np.deg2rad(h_deg)

        for j, offset in enumerate(np.eye(6) * h_deg):

            # Evaluate both sides of the current joint position.
            p1, r1 = self.tcp(q + offset)
            p0, r0 = self.tcp(q - offset)

            # Linear velocity in millimeters per radian.
            jac[:3, j] = (p1 - p0) / span

            # Angular velocity in the RB5 base frame.
            w = ((r1 - r0) / span) @ rotation.T
            skew = (w - w.T) / 2

            jac[3:, j] = (
                skew[2, 1],
                skew[0, 2],
                skew[1, 0],
            )

        return jac


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true",
    )

    args = parser.parse_args()

    # Create two independent simulation environments.
    with Simulation(
        workstation=SideBySide(),
    ) as baseline, Simulation(
        workstation=SideBySide(),
        kinematics_factory=CentralDifference,
        viewer=args.viewer,
    ) as custom:

        home = baseline.observe()["leader_positions"]

        steps = round(4 / baseline.dt)

        times = []
        reference = []
        measured = []

        start = time.monotonic()

        for i in range(steps + 1):

            if not custom.is_running():
                raise SystemExit("Viewer closed before completion")

            # Bend both elbows by 10 degrees and return home.
            q = home.copy()

            q[:, 3] -= (
                np.deg2rad(10)
                * np.sin(np.pi * i / steps) ** 2
            )

            # Apply identical commands to both implementations.
            for name, sim, path in (
                ("default", baseline, reference),
                ("custom", custom, measured),
            ):

                if i:
                    result = sim.step(q)

                    if not result["accepted"]:
                        raise SystemExit(
                            f"{name} step {i}: {result['reason']}"
                        )

                path.append(
                    sim.observe()["follower_endpoints"]
                )

            times.append(custom.data.time)

            if args.viewer:
                time.sleep(
                    max(
                        0,
                        start + i * custom.dt - time.monotonic(),
                    )
                )

    # Compare Cartesian endpoint trajectories.
    delta = np.subtract(measured, reference)

    error = 1000 * np.linalg.norm(delta, axis=2)

    travel = (
        1000
        * np.linalg.norm(
            np.diff(measured, axis=0),
            axis=2,
        ).sum(axis=0)
    )

    for j, side in enumerate(("Left", "Right")):

        print(
            f"{side} travel {travel[j]:.3f} mm, "
            f"peak difference {error[:, j].max():.9f} mm"
        )

    # Save both trajectories under the named experiment.
    out = current_run().file(
        "trajectories",
        "kinematics_comparison",
        ".npz",
    )

    np.savez_compressed(
        out,
        time_s=times,
        default_m=reference,
        custom_m=measured,
        difference_mm=error,
    )

    print("Saved", out)


if __name__ == "__main__":
    run_cli(main)
