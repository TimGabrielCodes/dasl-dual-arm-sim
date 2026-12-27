"""Live, read-only view of both RB-Y1 leader clutches and triggers.

Opens the leader serial port through HardwareLeaderSource (read-only guard),
prints one line per update so you can see clutch and trigger changes while
you operate them. Sends nothing to any follower.

Usage:
    python examples/leader_live_watch.py --seconds 60
Press Ctrl+C to stop early.
"""

import argparse
import sys
import time

from dasl_rb5_sim.inputs.leader_hardware import (
    DEFAULT_PORT,
    HardwareLeaderSource,
    LeaderError,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--hz", type=float, default=5.0,
                        help="print rate (lines per second)")
    args = parser.parse_args(argv)

    period = 1.0 / args.hz
    end = time.monotonic() + args.seconds
    last_key = None
    print("time_s  seq   L_clutch R_clutch  L_trig  R_trig  "
          "L_raw       R_raw       note", flush=True)

    try:
        with HardwareLeaderSource(args.port) as leader:
            leader.wait_first_frame(5.0)
            start = time.monotonic()
            while time.monotonic() < end:
                try:
                    f = leader.latest()
                except LeaderError as exc:
                    print(f"{time.monotonic() - start:6.2f}  LEADER ERROR: {exc}",
                          flush=True)
                    time.sleep(period)
                    continue

                key = (f.clutch_left, f.clutch_right)
                note = "<-- CLUTCH CHANGE" if key != last_key and last_key is not None else ""
                last_key = key
                print(f"{time.monotonic() - start:6.2f}  {f.seq:<5d} "
                      f"{int(f.clutch_left):<8d} {int(f.clutch_right):<8d} "
                      f"{f.trigger_left:<7d} {f.trigger_right:<7d} "
                      f"{f.raw_left:<11d} {f.raw_right:<11d} {note}",
                      flush=True)
                time.sleep(period)
    except KeyboardInterrupt:
        print("stopped by user", flush=True)
    except LeaderError as exc:
        print(f"leader failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
