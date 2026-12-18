"""Replay recorded RB-Y1 inputs through the RB5 workstation.

No physical hardware connection is required.
"""

import argparse
import csv
import time

from pathlib import Path

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import current_run, run_cli
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def load(path, sim):
    """Load and validate an entire leader recording."""

    # Obtain joint ordering from the active simulation.
    ids = [
        int(i)
        for arm in sim.arms
        for i in arm.leader
    ]

    names = [
        sim.model.joint(i).name
        for i in ids
    ]

    bounds = sim.model.jnt_range[ids]

    keys = [
        "time_s",
        "read_ms",
        "left_button",
        "right_button",
        *names,
        "issue",
    ]

    frames = []

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:

        rows = csv.DictReader(f)

        if sorted(rows.fieldnames or []) != sorted(keys):
            raise ValueError(
                "Expected an Example 19 CSV "
                "with 14 named joints"
            )

        for line, row in enumerate(rows, 2):

            try:
                # Reject incomplete or flagged measurements.
                if (
                    None in row
                    or None in row.values()
                    or row["issue"].strip()
                ):
                    raise ValueError(
                        row["issue"] or "Incomplete frame"
                    )

                t = float(row["time_s"])

                if (
                    not np.isfinite(t)
                    or t < 0
                    or not 0 <= float(row["read_ms"]) <= 100
                ):
                    raise ValueError(
                        "Invalid timestamp or read latency"
                    )

                # Reject missing or non-monotonic samples.
                if frames and not (
                    0 < t - frames[-1][0] <= 0.1
                ):
                    raise ValueError(
                        "Non-increasing time or gap over 100 ms"
                    )

                # Restore both independent clutch states.
                buttons = tuple(
                    {"True": True, "False": False}[row[k]]
                    for k in keys[2:4]
                )

                # Convert recorded degrees to radians.
                q = np.deg2rad([
                    float(row[k])
                    for k in names
                ])

                valid = (
                    np.isfinite(q)
                    & (q >= bounds[:, 0])
                    & (q <= bounds[:, 1])
                )

                if not valid.all():
                    raise ValueError(
                        f"Invalid angle at "
                        f"{names[np.argmin(valid)]}"
                    )

                frames.append(
                    (t, q.reshape(2, 7), buttons)
                )

            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"CSV line {line}: {exc}"
                ) from exc

    # Require a released starting configuration.
    if not frames or any(frames[0][2]):
        raise ValueError(
            "Start with both buttons released"
        )

    return frames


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

    args = parser.parse_args()

    with Simulation(
        viewer=False,
        workstation=SideBySide(),
        workstation_clearance=0.020,
    ) as sim:

        # Validate the recording before opening the viewer.
        frames = load(args.input, sim)

        if args.viewer:
            sim.open_viewer()

        def advance(q, buttons, label):
            """Execute one validated control interval."""

            if not sim.is_running():
                raise SystemExit(
                    "Viewer closed before completion"
                )

            result = sim.step(
                q,
                clutches=buttons,
            )

            if not result["accepted"]:
                raise SystemExit(
                    f"{label} rejected: "
                    f"{result['reason']}"
                )

            return result["observation"]

        # Align virtual leaders with the initial recording.
        # Both followers remain disengaged during alignment.
        first = frames[0][1]

        for _ in range(int(20 / sim.dt)):

            obs = advance(
                first,
                (False, False),
                "Alignment",
            )

            if np.max(
                np.abs(
                    obs["leader_positions"] - first
                )
            ) < 1e-8:
                break

        else:
            raise SystemExit(
                "Initial pose alignment failed"
            )

        poses = []
        tips = []

        start = time.monotonic()

        # Replay the original leader measurements.
        for i, (t, q, buttons) in enumerate(frames):

            # Match recorded wall-clock timing when visualizing.
            if args.viewer:
                time.sleep(
                    max(
                        0,
                        start
                        + (t - frames[0][0])
                        - time.monotonic(),
                    )
                )

            obs = advance(
                q,
                buttons,
                f"CSV line {i + 2}",
            )

            # Preserve accepted robot configurations.
            poses.append(sim.data.qpos.copy())

            tips.append(
                obs["follower_endpoints"]
            )

        stamps, targets, buttons = zip(*frames)

        # Save results using the experiment manager.
        out = current_run().file(
            "recordings",
            "leader_replay",
            ".npz",
        )

        np.savez_compressed(
            out,
            source=str(args.input.resolve()),
            source_time_s=stamps,
            leader_targets_rad=targets,
            buttons=buttons,
            follower_endpoints_m=tips,
            qpos=poses,
            dt=sim.dt,
            time_s=np.arange(len(poses)) * sim.dt,
        )

        # Calculate total Cartesian travel in millimeters.
        travel = (
            np.linalg.norm(
                np.diff(tips, axis=0),
                axis=2,
            ).sum(axis=0)
            * 1000
        )

        print("Accepted frames", len(poses))

        print(
            "Follower travel in mm [left, right]",
            travel.round(3),
        )

        print("Saved", out)


if __name__ == "__main__":
    try:
        run_cli(main)

    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
