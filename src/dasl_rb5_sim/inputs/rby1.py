"""Physical RB-Y1 input for the simulated DASL workstation.

Extends the original DASL leader communication interface
to support both physical leader arms.

Hardware communication is read-only.
"""

import argparse
import time

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import run_cli
from dasl_rb5_sim.scenes.connector_down import add_mount_argument, make_workstation


# Reuse the original DASL teleoperation implementation.
try:
    from dasl_rb5_sim._teleop import leader as api

except ModuleNotFoundError as exc:
    if exc.name != "dasl_rb5_sim._teleop":
        raise

    from teleop import leader as api


class CheckedPackets:
    """Preserve communication and device error reporting."""

    def __init__(self, handler):
        self.handler = handler

    def __getattr__(self, name):
        """Forward existing SDK functionality."""
        return getattr(self.handler, name)

    def readRx(self, port, device, length):
        """Validate individual joint responses."""

        data, status, error = self.handler.readRx(
            port, device, length
        )

        if status or error or len(data) != length:
            raise OSError(
                f"Invalid joint response from ID {device}"
            )

        return data, status, error

    def read4ByteTxRx(self, port, device, address):
        """Validate physical handle responses."""

        reply = self.handler.read4ByteTxRx(
            port, device, address
        )

        if reply[1] or reply[2]:
            raise OSError(
                f"Invalid handle response from ID {device}"
            )

        return reply


class DualRBY1Leader(api.LeaderArm):
    """Extend the original leader reader for dual-arm use."""

    def __init__(self, port):
        # Preserve the original connection implementation.
        super().__init__(port)

        self.ph = CheckedPackets(self.ph)

    def open(self, left_tool=True):
        """Initialize both physical arms and handles."""

        if not left_tool or list(api.JOINT_IDS) != list(range(7)):
            raise ValueError(
                "Expected two handles and right IDs 0 through 6"
            )

        # Reuse the original hardware initialization.
        errors = super().open(left_tool=True)

        if errors:
            return errors

        # Extend the original synchronized reader with
        # the seven additional left-arm encoders.
        for i in range(7, 14):

            _, status, error = self.ph.ping(
                self.port, i
            )

            if status or error or not self.sync.addParam(i):
                return [
                    f"Cannot initialize left joint {i}"
                ]

        return []

    def read_left_joints_rad(self):
        """Return the seven left-arm joint angles [rad].

        Reads from the synchronized response that
        read_joints_rad() has already received.
        """

        ticks = []

        for i in range(7, 14):

            key = (
                i,
                api.ADDR_PRESENT_POSITION,
                api.LEN_PRESENT_POSITION,
            )

            if not self.sync.isAvailable(*key):
                raise OSError(
                    f"Missing left joint {i}"
                )

            ticks.append(
                api.to_signed32(
                    self.sync.getData(*key)
                )
            )

        return (
            np.array(ticks)
            / api.TICKS_PER_REV
            * 2
            * np.pi
        )

    def read_tool_raw(self):
        """Return the validated (left, right) raw tool registers.

        Each value is the full 32-bit register: clutch in bits
        8-15 and gripper trigger in bits 16-31.
        """

        raws = []

        for raw in (
            self.read_left_button_raw(),
            self.read_button_raw(),
        ):

            if (
                raw is None
                or ((raw >> 8) & 255) not in (0, 1)
            ):
                raise OSError("Invalid clutch reading")

            raws.append(raw)

        return tuple(raws)

    def read_raw_frame(self):
        """Return leader positions and both raw tool registers.

        Row 0 contains the left leader, row 1 the right leader.
        """

        # The inherited method performs one synchronized
        # request containing all fourteen joint encoders.
        right = super().read_joints_rad()

        if right is None:
            raise OSError("Joint read failed")

        left = self.read_left_joints_rad()

        raw_left, raw_right = self.read_tool_raw()

        return np.stack([left, right]), raw_left, raw_right

    def read_frame(self):
        """Return both leader positions and clutch states.

        Joint positions are expressed in radians.

        Row 0 contains the left leader.
        Row 1 contains the right leader.
        """

        q, raw_left, raw_right = self.read_raw_frame()

        return q, (bool(raw_left & 256), bool(raw_right & 256))


def drive(sim, read):
    """Connect physical leader measurements to MuJoCo."""

    print("Release both handles and hold still until READY.")

    from .leader_hardware import LeaderStaleError, LeaderTimeoutError

    ready = False
    held = False
    stale = False

    while sim.is_running():

        start = time.monotonic()

        try:
            q, buttons = read()

        except LeaderStaleError as exc:
            # Freeze the simulated followers on stale input.
            if not stale:
                print(f"HELD | {exc} | Release both buttons.")

            stale = True
            held = True
            ready = False

            # Keep the viewer responsive.
            sim.render()

            time.sleep(
                max(0.0, sim.dt - (time.monotonic() - start))
            )

            continue

        except LeaderTimeoutError as exc:
            # Stop the session on a communication timeout.
            print(f"STOP | {exc}")
            return

        stale = False

        if time.monotonic() - start > 0.1:
            raise TimeoutError("Stale leader frame")

        # Prevent engagement during initialization.
        if not ready and any(buttons):
            sim.render()

        else:
            advance = sim.recover if held else sim.step
            result = advance(
                q,
                clutches=buttons,
            )

            if not result["accepted"]:
                if not held:
                    print(
                        "HELD |",
                        result["reason"],
                        "| Release both buttons and adjust.",
                    )

                held = True
                ready = False

                sim.render()

                time.sleep(
                    max(
                        0,
                        sim.dt - (time.monotonic() - start),
                    )
                )

                continue

            held = False

            actual = result["observation"][
                "leader_positions"
            ]

            if (
                not ready
                and np.max(np.abs(actual - q))
                < np.deg2rad(0.5)
            ):
                ready = True

                print(
                    "READY | Hold each button to "
                    "engage its follower."
                )

        elapsed = time.monotonic() - start

        time.sleep(
            max(0, sim.dt - elapsed)
        )


def main():
    """Launch the physical leader workstation."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="/dev/rby1_leader_arm",
    )

    add_mount_argument(parser)
    args = parser.parse_args()
    print("Simulation mount:", args.mount)

    if api.read_latency_timer(args.port) != 1:
        raise SystemExit(
            "Check leader port and FTDI "
            "latency_timer (1 ms required)"
        )

    with Simulation(
        viewer=True,
        workstation=make_workstation(args.mount),
        workstation_clearance=0.020,
    ) as sim:

        # Imported here because leader_hardware imports this module.
        from .leader_hardware import HardwareLeaderSource

        # The source owns the bus, checks frame age, and closes the
        # port on exit. drive() is unchanged.
        with HardwareLeaderSource(args.port) as source:
            source.wait_first_frame(1.0)
            drive(sim, source.read)


if __name__ == "__main__":
    try:
        run_cli(main)

    except KeyboardInterrupt:
        print("Stopped.")
