"""Read-only RB-Y1 diagnostic.

Synthetic input is used by default.
Physical input must be explicitly requested.
"""

import argparse
import csv
import os
import time
import xml.etree.ElementTree as ET

from pathlib import Path

import numpy as np

from dasl_rb5_sim.core.run import current_run, run_cli
from dasl_rb5_sim.inputs.rby1 import DualRBY1Leader, api


def limits():
    """Read the original RB-Y1 joint limits."""

    default = (
        Path(api.__file__).resolve().parents[1]
        / "assets/leader_arm/model.urdf"
    )

    root = ET.parse(
        Path(
            os.getenv("DASL_LEADER_URDF", default)
        ).expanduser()
    )

    # Simulator ordering is left followed by right.
    ids = [*range(7, 14), *range(7)]

    names = []
    bounds = []

    for i in ids:

        joint, = [
            j for j in root.findall("joint")
            if j.get("name", "").startswith(f"J{i}_")
        ]

        names.append(joint.get("name"))

        limit = joint.find("limit")

        bounds.append([
            float(limit.get(k))
            for k in ("lower", "upper")
        ])

    return names, np.array(bounds)


def demo(n):
    """Generate synthetic leader measurements at home."""

    q = np.zeros((2, 7))

    q[:, 1] = [35, -35]

    # Independent elbow movements.
    q[:, 3] = (
        -45
        + 5 * np.sin(n / 25)
        * np.array([1, -1])
    )

    # Exercise all four clutch combinations.
    buttons = (
        bool(n // 50 % 2),
        bool(n // 100 % 2),
    )

    return np.deg2rad(q), buttons


def monitor(read, frames, mode):
    """Monitor and record both leader arms."""

    names, bounds = limits()

    path = current_run().file(
        "diagnostics",
        f"leaders_{mode}",
        ".csv",
    )

    print(mode, "| Left then right | degrees |", path)

    failures = 0
    violations = 0
    late = 0

    seen = set()

    with path.open("w", newline="") as f:

        log = csv.writer(f)

        log.writerow([
            "time_s",
            "read_ms",
            "left_button",
            "right_button",
            *names,
            "issue",
        ])

        start = time.monotonic()

        for n in range(frames):

            t = time.monotonic()

            try:
                q, buttons = read(n)

                ms = (time.monotonic() - t) * 1000

                if (
                    ms > 100
                    or q.shape != (2, 7)
                    or not np.isfinite(q).all()
                ):
                    raise OSError(
                        "Stale or invalid joint frame"
                    )

            except OSError as exc:

                failures += 1

                log.writerow([
                    t - start,
                    (time.monotonic() - t) * 1000,
                    *[""] * 16,
                    str(exc),
                ])

                print("Read failure", failures, exc)

                raise

            seen.add(buttons)

            late += int(ms > 20)

            # Validate all fourteen joints against the URDF.
            v = q.ravel()

            bad = np.flatnonzero(
                (v < bounds[:, 0])
                | (v > bounds[:, 1])
            )

            issue = " ".join(names[i] for i in bad)

            violations += int(bool(issue))

            deg = np.rad2deg(q)

            # Record every measurement.
            log.writerow([
                t - start,
                ms,
                *buttons,
                *deg.ravel(),
                issue,
            ])

            # Print twice per second or on a violation.
            if n % 25 == 0 or issue:

                print(
                    f"{t-start:.2f}s | "
                    f"buttons {buttons} | "
                    f"{ms:.2f} ms",
                    issue,
                )

                print(deg.round(2))

            # Target the existing 50 Hz control frequency.
            time.sleep(
                max(
                    0,
                    0.02 - (time.monotonic() - t),
                )
            )

    hz = frames / (time.monotonic() - start)

    print(
        f"{hz:.1f} Hz | "
        f"reads over 20 ms {late} | "
        f"failures {failures}"
    )

    print("Button combinations observed", len(seen), "/ 4")

    print("Frames outside URDF limits", violations)

    if violations:
        raise SystemExit(
            "Inspect the flagged readings before teleoperation."
        )


def main():
    """Select synthetic or physical leader input."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hardware",
        action="store_true",
    )

    parser.add_argument(
        "--seconds",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.seconds < 1:
        parser.error("Use at least one second")

    frames = args.seconds * 50

    # Home mode never opens a physical device.
    if not args.hardware:
        return monitor(
            demo,
            frames,
            "synthetic",
        )

    # Physical hardware requires explicit selection.
    port = "/dev/rby1_leader_arm"

    if api.read_latency_timer(port) != 1:
        raise SystemExit(
            "Check the leader device and "
            "1 ms FTDI latency setting"
        )

    bus = DualRBY1Leader(port)

    try:
        errors = bus.open()

        if errors:
            raise SystemExit(str(errors))

        monitor(
            lambda _: bus.read_frame(),
            frames,
            "physical",
        )

    finally:
        bus.close()


if __name__ == "__main__":
    try:
        run_cli(main)

    except (KeyboardInterrupt, OSError) as exc:
        raise SystemExit(
            f"Diagnostic stopped {exc}"
        )
