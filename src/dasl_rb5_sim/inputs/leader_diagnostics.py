"""Read-only command-line diagnostics for the physical RB-Y1 leaders.

Usage (run only after the hardware phase is approved):

    python -m dasl_rb5_sim.inputs.leader_diagnostics check
    python -m dasl_rb5_sim.inputs.leader_diagnostics scan
    python -m dasl_rb5_sim.inputs.leader_diagnostics monitor --seconds 30
    python -m dasl_rb5_sim.inputs.leader_diagnostics monitor --synthetic --seconds 2

``check`` never opens the bus. ``scan`` and ``monitor`` open the bus,
which sends pings and sync-read packets only, enforced by the
read-only guard in ``leader_hardware``. ``--synthetic`` uses a generated
frame source and never touches a device.

Exit codes: 0 pass, 1 hardware or connection error, 2 configuration
error, 3 joint readings outside the URDF limits.
"""

import argparse
import csv
import importlib.util
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from ..paths import URDF
from .leader_hardware import (
    DEFAULT_PORT,
    HardwareLeaderSource,
    LeaderConnectionError,
    LeaderError,
    LeaderStaleError,
    LeaderTimeoutError,
)
from .rby1 import api

EXIT_OK = 0
EXIT_HARDWARE = 1
EXIT_CONFIG = 2
EXIT_LIMITS = 3

MONITOR_RATE_HZ = 50


def urdf_limits(path=URDF):
    """Return joint names and (14, 2) limits in radians, left then right."""
    root = ET.parse(path).getroot()

    # Simulator ordering: left arm (IDs 7-13), then right arm (IDs 0-6).
    ids = [*range(7, 14), *range(7)]

    names = []
    bounds = []

    for i in ids:
        matches = [j for j in root.findall("joint") if j.get("name", "").startswith(f"J{i}_")]

        if len(matches) != 1:
            raise ValueError(f"Expected one URDF joint for ID {i}")

        joint = matches[0]
        limit = joint.find("limit")

        names.append(joint.get("name"))
        bounds.append([float(limit.get("lower")), float(limit.get("upper"))])

    return names, np.array(bounds)


def raw_tool(button, trigger):
    """Encode a tool register: clutch in bits 8-15, trigger in bits 16-31."""
    return (trigger << 16) | (button << 8)


class SyntheticLeaderBus:
    """Generated leader readings with the same interface as DualRBY1Leader."""

    def __init__(self, *_args):
        self.count = 0

    def open(self):
        return []

    def close(self):
        pass

    def read_raw_frame(self):
        n = self.count
        self.count += 1

        q = np.zeros((2, 7))
        q[:, 1] = np.deg2rad([35.0, -35.0])
        q[:, 3] = np.deg2rad(-45.0 + 5.0 * np.sin(n / 25.0) * np.array([1.0, -1.0]))

        left_button = n // 50 % 2
        right_button = n // 100 % 2

        return q, raw_tool(left_button, 500), raw_tool(right_button, 1000)


def check(port):
    """Inspect the device node and configuration without opening the bus."""
    print("Device:", port)

    if not os.path.exists(port):
        print("FAIL: device node does not exist (udev link, USB cable, or port name)")
        return EXIT_HARDWARE

    print("Realpath:", os.path.realpath(port))

    latency = api.read_latency_timer(port)
    print("FTDI latency_timer (ms):", latency)

    if latency != 1:
        print("FAIL: latency_timer must be 1 ms")
        return EXIT_HARDWARE

    if importlib.util.find_spec("dynamixel_sdk") is None:
        print("FAIL: dynamixel_sdk is not installed in this environment")
        return EXIT_CONFIG

    try:
        names, _ = urdf_limits()
    except (OSError, ET.ParseError, ValueError) as error:
        print("FAIL: cannot read leader URDF limits:", error)
        return EXIT_CONFIG

    print(f"URDF limits loaded for {len(names)} joints")
    print("PASS: device and configuration checks succeeded (no bus opened)")
    return EXIT_OK


def scan(port, bus_factory):
    """Open the bus, confirm every leader ID answers a ping, then close."""
    source = HardwareLeaderSource(port, bus_factory=bus_factory)

    try:
        source.open()
    except LeaderConnectionError as error:
        print("FAIL:", error)
        return EXIT_HARDWARE
    finally:
        source.close()

    print("PASS: all leader IDs answered the read-only ping sequence")
    return EXIT_OK


def default_csv_path():
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / "leader_diagnostics" / f"leaders_{stamp}.csv"


def monitor(args, bus_factory, clock):
    """Stream leader frames for a fixed duration and log them to CSV."""
    try:
        names, bounds = urdf_limits()
    except (OSError, ET.ParseError, ValueError) as error:
        print("FAIL: cannot read leader URDF limits:", error)
        return EXIT_CONFIG

    if args.synthetic:
        factory = SyntheticLeaderBus
    else:
        factory = bus_factory

    path = Path(args.csv) if args.csv else default_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    source = HardwareLeaderSource(
        args.port,
        bus_factory=factory,
        clock=clock or time.monotonic,
        max_age_s=args.max_age,
        timeout_s=args.timeout,
        max_failures=args.max_failures,
    )

    try:
        source.open()
    except LeaderConnectionError as error:
        print("FAIL:", error)
        return EXIT_HARDWARE

    source.start()

    header = [
        "time_s",
        "seq",
        "age_ms",
        "read_ms",
        "clutch_left",
        "clutch_right",
        "trigger_left",
        "trigger_right",
        "raw_left",
        "raw_right",
        *names,
        "issue",
    ]

    exit_code = EXIT_OK
    violations = 0
    stale = 0
    timeouts = 0
    frames = 0
    combos = Counter()
    period = 1.0 / MONITOR_RATE_HZ
    start = time.monotonic()

    print("Mode:", "synthetic" if args.synthetic else "physical", "| CSV:", path)

    try:
        with path.open("w", newline="") as handle:
            log = csv.writer(handle)
            log.writerow(header)

            for n in range(int(args.seconds * MONITOR_RATE_HZ)):
                tick = time.monotonic()
                issue = ""
                blank = [""] * (len(header) - 1)

                try:
                    frame = source.latest()
                except LeaderConnectionError as error:
                    print("CONNECTION LOST:", error)
                    log.writerow([tick - start, *blank, str(error)])
                    exit_code = EXIT_HARDWARE
                    break
                except LeaderStaleError as error:
                    stale += 1
                    issue = f"stale: {error}"
                except LeaderTimeoutError as error:
                    timeouts += 1
                    issue = f"timeout: {error}"
                else:
                    frames += 1
                    flat = frame.q.ravel()
                    bad = np.flatnonzero((flat < bounds[:, 0]) | (flat > bounds[:, 1]))

                    if bad.size:
                        violations += 1
                        issue = "outside URDF limits: " + " ".join(names[i] for i in bad)

                    combos[(frame.clutch_left, frame.clutch_right)] += 1

                    log.writerow([
                        tick - start,
                        frame.seq,
                        (clock() if clock else time.monotonic()) - frame.t_mono,
                        frame.read_ms,
                        int(frame.clutch_left),
                        int(frame.clutch_right),
                        frame.trigger_left,
                        frame.trigger_right,
                        frame.raw_left,
                        frame.raw_right,
                        *np.rad2deg(flat).round(3),
                        issue,
                    ])

                    time.sleep(max(0.0, period - (time.monotonic() - tick)))
                    continue

                # Stale and timeout rows are recorded without a frame.
                log.writerow([tick - start, *blank, issue])
                time.sleep(max(0.0, period - (time.monotonic() - tick)))
    finally:
        complete = source.close()

    elapsed = time.monotonic() - start
    rate = frames / elapsed if elapsed > 0 else 0.0

    print(f"{rate:.1f} Hz | frames {frames} | stale {stale} | timeouts {timeouts}")
    print(
        f"read failures {source.stats.failures} | unchanged {source.stats.unchanged} "
        f"| late {source.stats.late} | URDF violations {violations}"
    )
    print("Clutch combinations (left, right):", dict(combos))

    if not complete:
        print("WARNING: reader did not stop within the shutdown timeout")

    if exit_code == EXIT_OK and violations:
        exit_code = EXIT_LIMITS

    return exit_code


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("check", "scan", "monitor"):
        item = sub.add_parser(name)
        item.add_argument("--port", default=DEFAULT_PORT)

        if name == "monitor":
            item.add_argument("--seconds", type=int, default=5)
            item.add_argument("--csv", default=None)
            item.add_argument("--synthetic", action="store_true")
            item.add_argument("--max-age", type=float, default=0.05)
            item.add_argument("--timeout", type=float, default=0.1)
            item.add_argument("--max-failures", type=int, default=3)

    return parser


def main(argv=None, *, bus_factory=None, clock=None):
    """Run a diagnostics command and return its exit code."""
    args = build_parser().parse_args(argv)

    try:
        if args.command == "check":
            return check(args.port)

        if args.command == "scan":
            return scan(args.port, bus_factory)

        if args.seconds < 1:
            print("Use at least one second")
            return EXIT_CONFIG

        return monitor(args, bus_factory, clock)

    except KeyboardInterrupt:
        print("Stopped.")
        return EXIT_HARDWARE
    except LeaderError as error:
        print("FAIL:", error)
        return EXIT_HARDWARE


if __name__ == "__main__":
    sys.exit(main())
