"""Live digital twin of two physical RB5-850 followers.

Reads measured encoder positions through RBPodo.
Supports both Real and Simulation controller modes.
Never sends physical movement commands.
"""

import time

import numpy as np
from rbpodo import CobotData

from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation


CONTROLLERS = {
    "left": "10.0.2.6",
    "right": "10.0.2.7",
}

PERIOD_S = 0.02
TIMEOUT_S = 0.05
STALE_S = 0.25


class PhysicalArm:
    """Independent read-only connection to one CB06."""

    def __init__(self, side, ip):
        self.side = side
        self.ip = ip
        self.channel = None

        self.joints_deg = None
        self.last_received = None
        self.last_error = None
        self.mode = None

        self.frames = 0
        self.failures = 0

    def read(self):
        try:
            if self.channel is None:
                self.channel = CobotData(self.ip)

            packet = self.channel.request_data(TIMEOUT_S)

            if packet is None:
                raise TimeoutError("Telemetry timeout")

            state = packet.sdata

            initialization = int(state.init_state_info) & 0x3F

            if initialization != 6:
                raise RuntimeError(
                    f"Uninitialized: {initialization}"
                )

            q = np.asarray(
                state.jnt_ang,
                dtype=float,
            ).copy()

            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError("Invalid encoder positions")

            self.joints_deg = q
            self.mode = int(state.real_vs_simulation_mode)
            self.last_received = time.monotonic()
            self.last_error = None
            self.frames += 1

            return True

        except Exception as exc:
            self.failures += 1
            self.last_error = str(exc)

            # Preserve the last valid pose.
            return False

    def status(self):
        if self.last_received is None:
            return "WAITING"

        age = time.monotonic() - self.last_received

        if age > STALE_S:
            return f"STALE ({age * 1000:.0f} ms)"

        if self.last_error:
            return "HOLD"

        return "RECEIVING"


def main():
    arms = {
        side: PhysicalArm(side, ip)
        for side, ip in CONTROLLERS.items()
    }

    print("Connecting to both CB06 controllers...")
    print("READ ONLY | No robot commands")

    # Acquire both initial poses before opening the viewer.
    while not all(
        arm.joints_deg is not None
        for arm in arms.values()
    ):
        for arm in arms.values():
            arm.read()

            if arm.last_error:
                print(arm.side, arm.last_error)

        time.sleep(0.05)

    with Simulation(
        viewer=False,
        workstation=DASLWorkstation(),
        workstation_clearance=0.020,
    ) as sim:

        # Retrieve the six follower joint addresses for each arm.
        addresses = {
            arm.side: sim.model.jnt_qposadr[
                np.asarray(arm.follower, dtype=int)
            ]
            for arm in sim.arms
        }

        def update_pose(side):
            # Direct encoder-to-joint mapping.
            # No wrapping, clipping, IK or motion planning.
            sim.data.qpos[addresses[side]] = np.deg2rad(
                arms[side].joints_deg
            )

        for side in arms:
            update_pose(side)

        sim.open_viewer()

        print("\n===== DUAL RB5 DIGITAL TWIN =====")
        print("Left:  10.0.2.6")
        print("Right: 10.0.2.7")
        print("Source: measured joint encoders")
        print("Motion commands: DISABLED")
        print("Ctrl+C to exit\n")

        report = time.monotonic()

        while sim.is_running():
            started = time.monotonic()

            # Independent updates. A failed request on one
            # controller does not reject the other arm's pose.
            for side, arm in arms.items():
                if arm.read():
                    update_pose(side)

            # Render the measured geometry without stepping
            # the simulation's physics or running its planners.
            sim.render()

            now = time.monotonic()

            if now - report >= 1.0:
                elapsed = now - report

                for side, arm in arms.items():
                    print(
                        f"{side.upper():5} | "
                        f"{arm.status()} | "
                        f"{arm.frames / elapsed:.1f} Hz | "
                        f"{arm.joints_deg.round(3)}"
                    )

                    if arm.last_error:
                        print("  Error:", arm.last_error)

                    arm.frames = 0

                report = now

            time.sleep(
                max(0.0, PERIOD_S - (time.monotonic() - started))
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDigital twin stopped.")
