"""Live dual RB-Y1 dashboard. Synthetic unless --hardware is supplied."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import numpy as np

from dasl_rb5_sim.inputs.leader_diagnostics import SyntheticLeaderBus, check
from dasl_rb5_sim.inputs.leader_hardware import (
    DEFAULT_PORT, HardwareLeaderSource, LeaderError,
)
from dasl_rb5_sim.inputs.rby1 import DualRBY1Leader

JOINTS = (
    "Shoulder pitch", "Shoulder roll", "Shoulder yaw", "Elbow",
    "Wrist yaw 1", "Wrist pitch", "Wrist yaw 2",
)


class DisplayLeader(DualRBY1Leader):
    """Keep the original error visible if the serial port was busy."""

    def close(self):
        if self.port.ser is not None:
            super().close()


def button(pressed):
    return "PRESSED" if pressed else "released"


def dashboard(frame, stats, mode):
    """Render one complete frame in simulator order, left then right."""
    left, right = np.degrees(frame.q)
    rows = [
        f"DASL | RB-Y1 LEADERS | {mode} | READ ONLY",
        "=" * 48,
        f"{'Joint (degrees)':<17}{'LEFT':>14}{'RIGHT':>14}",
        "-" * 45,
    ]
    for i, name in enumerate(JOINTS):
        rows.append(
            f"{name:<17}  J{i+7:<2} {left[i]:+8.2f}  J{i:<2} {right[i]:+8.2f}"
        )

    rows += [
        "-" * 45,
        f"{'Clutch':<17}{button(frame.clutch_left):>14}{button(frame.clutch_right):>14}",
        f"{'Trigger (raw)':<17}{frame.trigger_left:>14}{frame.trigger_right:>14}",
        "=" * 48,
        f"Frame number   : {frame.seq}",
        f"Read time      : {frame.read_ms:.2f} ms",
        f"Read failures  : {stats.failures}",
        f"Late readings  : {stats.late}",
        "",
        "Press Ctrl+C to stop.",
    ]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true",
                        help="Read physical leaders via the guarded USB reader")
    parser.add_argument("--seconds", type=int, help="Stop after N seconds")
    parser.add_argument(
        "--csv", type=Path,
        help="Save raw dual-leader inputs to a new CSV file",
    )
    parser.add_argument("--viewer", action="store_true",
                        help="Show the live MuJoCo workstation")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds < 1:
        parser.error("--seconds must be positive")

    if args.hardware and check(DEFAULT_PORT):
        return 1

    factory = DisplayLeader if args.hardware else SyntheticLeaderBus
    mode = "PHYSICAL" if args.hardware else "SYNTHETIC"
    home = "\033[H" if sys.stdout.isatty() else ""
    clear = home + "\033[2J" if home else ""

    try:
        with ExitStack() as stack:
            if args.viewer:
                from dasl_rb5_sim.simulation import Simulation
                from dasl_rb5_sim.scenes.side_by_side import SideBySide
                from dasl_rb5_sim.inputs.rby1 import drive

                sim = stack.enter_context(
                    Simulation(viewer=True, workstation=SideBySide())
                )

            source = stack.enter_context(
                HardwareLeaderSource(bus_factory=factory)
            )
            source.wait_first_frame(2.0)

            writer = None
            handle = None
            if args.csv is not None:
                args.csv.parent.mkdir(parents=True, exist_ok=True)
                handle = stack.enter_context(
                    args.csv.open("x", newline="")
                )
                writer = csv.writer(handle)
                writer.writerow([
                    "time_s", "seq", "age_ms", "read_ms",
                    "clutch_left", "clutch_right",
                    "trigger_left", "trigger_right",
                    "raw_left", "raw_right",
                    *[f"{side}_joint_{j}_deg"
                      for side in ("left", "right")
                      for j in range(7)],
                    "issue",
                ])

            start = time.monotonic()
            next_display = start
            next_sample = start
            recorded = 0
            last_seq = None
            period = 1.0 / 50.0

            print(clear, end="")
            class SessionEnded(Exception):
                pass

            def read():
                nonlocal last_seq, recorded, next_display

                if args.seconds is not None and time.monotonic() - start >= args.seconds:
                    raise SessionEnded

                frame = source.latest()
                tick = time.monotonic()

                if frame.read_ms > 100:
                    raise TimeoutError(
                        "Leader read exceeded 100 ms"
                    )

                # Record each newly acquired frame once.
                if writer is not None and frame.seq != last_seq:
                    angles = np.degrees(frame.q).ravel()
                    if angles.shape != (14,) or not np.isfinite(angles).all():
                        raise ValueError("Invalid leader joint data")

                    writer.writerow([
                        tick - start,
                        frame.seq,
                        (tick - frame.t_mono) * 1000.0,
                        frame.read_ms,
                        int(frame.clutch_left),
                        int(frame.clutch_right),
                        frame.trigger_left,
                        frame.trigger_right,
                        frame.raw_left,
                        frame.raw_right,
                        *angles.tolist(),
                        "",
                    ])
                    recorded += 1
                    last_seq = frame.seq
                    if recorded % 50 == 0:
                        handle.flush()

                if args.viewer and tick >= next_display:
                    status = f"REC {recorded}" if writer else "PREVIEW"
                    print(f"{status} | {tick-start:.1f}s | "
                          f"L {button(frame.clutch_left)} | R {button(frame.clutch_right)}",
                          flush=True)
                    next_display = tick + 1.0
                elif tick >= next_display:
                    screen = dashboard(
                        frame, source.stats, mode
                    )
                    screen += (
                        f"\nRecording      : "
                        f"{'ON' if writer else 'OFF'}"
                        f" | Frames: {recorded}"
                    )
                    print(home + screen, flush=True)
                    next_display = tick + 0.1

                # The CSV and simulation share this exact measurement.
                return frame.q.copy(), (bool(frame.clutch_left), bool(frame.clutch_right))

            try:
                if args.viewer:
                    drive(sim, read)
                else:
                    while True:
                        read()
                        next_sample += period
                        time.sleep(max(0.0, next_sample - time.monotonic()))
            except (SessionEnded, KeyboardInterrupt):
                pass

            if handle is not None:
                handle.flush()
                print(
                    f"\nSaved {recorded} frames to {args.csv}"
                )
    except KeyboardInterrupt:
        pass
    except (LeaderError, OSError) as error:
        print(f"{clear}Display stopped. {error}")
        return 1

    print("Display stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
