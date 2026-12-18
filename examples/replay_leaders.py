"""Replay recorded RB-Y1 inputs through the RB5 workstation.

No physical hardware connection is required.
"""

import argparse

from pathlib import Path

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import current_run, run_cli
from dasl_rb5_sim.scenes.side_by_side import SideBySide


from dasl_rb5_sim.recording.replay import replay_leaders


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--viewer",
        action="store_true",
    )

    parser.add_argument(
        "--timing",
        choices=["fixed", "timestamp"],
        default="fixed",
        help="Select replay timing strategy.",
    )

    args = parser.parse_args()

    with Simulation(
        viewer=args.viewer,
        workstation=SideBySide(),
        workstation_clearance=0.020,
    ) as sim:

        result = replay_leaders(
            sim,
            args.input,
            realtime=args.viewer,
            timing=args.timing,
        )

        duration = np.ptp(result["source_time_s"])

        span = np.ptp(result["time_s"])

        print(
            f"{args.timing} | "
            f"Source {duration:.6f} s | "
            f"Replay {span:.6f} s"
        )

        print(
            f"Duration difference "
            f"{(span-duration)*1000:+.3f} ms"
        )

        out = current_run().file(
            "recordings",
            "leader_replay",
            ".npz",
        )

        np.savez_compressed(out, **result)

        tips = result["follower_endpoints_m"]

        # Calculate total Cartesian travel in millimeters.
        travel = (
            np.linalg.norm(
                np.diff(tips, axis=0),
                axis=2,
            ).sum(axis=0)
            * 1000
        )

        print("Accepted frames", len(tips))

        print(
            "Follower travel in mm [left, right]",
            travel.round(3),
        )

        print("Saved", out)


if __name__ == "__main__":
    try:
        run_cli(main)

    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
