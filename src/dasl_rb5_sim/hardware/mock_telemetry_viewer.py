"""Offline RB5 mock telemetry visualization.

Uses the existing DASL side-by-side workstation.

Features:
    - Independent left and right RB5 telemetry
    - Model-based joint limits
    - Smooth synthetic joint motion
    - Live telemetry diagnostics
    - Simulated communication failures
    - Existing MuJoCo viewer and camera controls

No physical hardware connections or motor commands.

Run normally:
    python -m dasl_rb5_sim.hardware.mock_telemetry_viewer

Simulate a communication failure:
    python -m dasl_rb5_sim.hardware.mock_telemetry_viewer --demo-fault
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.scenes.connector_down import add_mount_argument, make_workstation

from .telemetry import MockRB5Telemetry
from .telemetry_bridge import RB5TelemetryBridge


# ============================================================
# CONFIGURATION
# ============================================================

TELEMETRY_FREQUENCY_HZ = 50.0

MOTION_FREQUENCY_HZ = 0.15

MOTION_AMPLITUDE_DEG = 7.0

WORKSTATION_CLEARANCE_M = 0.020

DIAGNOSTIC_INTERVAL_S = 1.0

FAULT_START_S = 3.0
FAULT_END_S = 5.0


# ============================================================
# MOCK TELEMETRY GENERATOR
# ============================================================


class PoseMock(MockRB5Telemetry):
    """Generate smooth synthetic motion from the initial RB5 pose.

    Each joint uses its actual model limits.

    Synthetic motion is biased toward the available joint
    range when a joint starts near one of its limits.
    """

    def __init__(
        self,
        side,
        initial,
        joint_limits,
    ):
        super().__init__(
            side,
            amplitude_rad=np.deg2rad(MOTION_AMPLITUDE_DEG),
            frequency_hz=MOTION_FREQUENCY_HZ,
        )

        # Preserve the original simulation configuration.
        self.initial = np.asarray(
            initial,
            dtype=float,
        ).copy()

        self.joint_limits = np.asarray(
            joint_limits,
            dtype=float,
        ).copy()

        # Validate the supplied model information.
        if self.initial.shape != (6,):
            raise ValueError(f"{side}: expected six initial joint positions.")

        if self.joint_limits.shape != (6, 2):
            raise ValueError(f"{side}: expected six joint-limit pairs.")

        if not np.isfinite(self.initial).all():
            raise ValueError(f"{side}: non-finite initial joint positions.")

        if not np.isfinite(self.joint_limits).all():
            raise ValueError(f"{side}: non-finite joint limits.")

        self.lower = self.joint_limits[:, 0]
        self.upper = self.joint_limits[:, 1]

        if np.any(self.lower >= self.upper):
            raise ValueError(f"{side}: invalid joint limits.")

        if np.any((self.initial < self.lower) | (self.initial > self.upper)):
            raise ValueError(f"{side}: initial pose exceeds joint limits.")

        # ----------------------------------------------------
        # Determine available motion in both directions.
        # ----------------------------------------------------

        positive_room = self.upper - self.initial
        negative_room = self.initial - self.lower

        # Alternate the preferred direction of each joint.
        direction = np.array(
            [1, -1, 1, -1, 1, -1],
            dtype=float,
        )

        # Generate opposite motion for the right follower.
        if side == "right":
            direction *= -1.0

        # Near a joint limit, prefer motion away from it.
        direction = np.where(
            positive_room < self.amplitude_rad,
            -1.0,
            direction,
        )

        direction = np.where(
            negative_room < self.amplitude_rad,
            1.0,
            direction,
        )

        available_room = np.where(
            direction > 0,
            positive_room,
            negative_room,
        )

        # Restrict synthetic excursions to the available range.
        self.excursion = direction * np.minimum(
            self.amplitude_rad,
            available_room,
        )

        # Give each joint a slightly different frequency.
        self.frequencies = self.frequency_hz * np.array(
            [1.0, 0.8, 1.2, 0.7, 1.1, 0.9],
            dtype=float,
        )

        # Begin motion on the first successful telemetry read.
        self.motion_start = None

    def read(self):
        """Return one synthetic telemetry sample."""

        # Reuse the original telemetry implementation for
        # timestamps, sequence numbers and connection status.
        sample = super().read()

        if self.motion_start is None:
            self.motion_start = sample.timestamp

        elapsed = sample.timestamp - self.motion_start

        # Smooth periodic motion.
        #
        # The interpolation factor remains between 0 and 1.
        # At elapsed=0, every joint starts at its initial pose.
        phase = 2.0 * np.pi * self.frequencies * elapsed

        interpolation = 0.5 * (1.0 - np.cos(phase))

        positions = self.initial + self.excursion * interpolation

        # Protect synthetic output against floating-point
        # rounding at the exact model boundaries.
        positions = np.clip(
            positions,
            self.lower,
            self.upper,
        )

        return replace(
            sample,
            joint_positions_rad=tuple(float(value) for value in positions),
        )


# ============================================================
# TELEMETRY PROCESSING
# ============================================================


def poll(bridge, side, source):
    """Read and validate one independent telemetry source."""

    try:
        sample = source.read()

    except (ConnectionError, TimeoutError) as exc:
        return str(exc) or type(exc).__name__, None

    # Prevent a mislabeled telemetry source from updating
    # the incorrect follower.
    if sample.arm != side:
        return (
            f"Expected {side}, received {sample.arm}",
            None,
        )

    # Validate before applying the sample to MuJoCo.
    result = bridge.apply(
        sample,
        now=time.monotonic(),
    )

    if not result.valid:
        return (
            ", ".join(result.errors) or "Invalid sample",
            None,
        )

    return "", sample.timestamp


# ============================================================
# INITIALIZATION DIAGNOSTICS
# ============================================================


def print_configuration(sim, bridge):
    """Display the active simulation and telemetry configuration."""

    print("\n" + "=" * 70)
    print("DASL RB5 MOCK TELEMETRY")
    print("=" * 70)

    print("Mode                : OFFLINE MOCK")
    print("Physical hardware   : DISABLED")
    print("Workstation         :", type(sim.workstation).__name__)
    print("Telemetry target    :", TELEMETRY_FREQUENCY_HZ, "Hz")
    print("Motion excursion    :", MOTION_AMPLITUDE_DEG, "degrees")
    print("Motion frequency    :", MOTION_FREQUENCY_HZ, "Hz")
    print(
        "Workstation clearance:",
        WORKSTATION_CLEARANCE_M * 1000,
        "mm",
    )

    print("\n===== FOLLOWER CONFIGURATION =====")

    for side, ids in bridge.joint_ids.items():
        addresses = bridge.qpos_addresses[side]

        initial = np.degrees(sim.data.qpos[addresses])

        limits = np.degrees(sim.model.jnt_range[ids])

        print(f"\n{side.upper()} RB5")

        print("Joint IDs:", ids.tolist())

        print(f"{'Joint':<8}{'Current':>12}{'Minimum':>12}{'Maximum':>12}")

        for index, (angle, bounds) in enumerate(
            zip(initial, limits),
            start=1,
        ):
            print(f"J{index:<7}{angle:>12.2f}{bounds[0]:>12.2f}{bounds[1]:>12.2f}")

    print("\n" + "=" * 70)
    print("Starting mock telemetry...")
    print("=" * 70 + "\n")


# ============================================================
# LIVE TELEMETRY DIAGNOSTICS
# ============================================================


def print_diagnostics(
    sim,
    addresses,
    counts,
    last_good,
    status,
    now,
    report,
):
    """Display current follower positions and telemetry health."""

    print("\n" + "-" * 75)

    for side, addr in addresses.items():
        stamp = last_good[side]

        if stamp is None:
            age = "N/A"
        else:
            age = f"{1000 * (now - stamp):.1f} ms"

        frequency = counts[side] / (now - report)

        positions = np.degrees(sim.data.qpos[addr])

        state = "HOLD" if status[side] else "OK"

        print(f"{side.upper():<7} {state:<5} | {frequency:5.1f} Hz | Age: {age}")

        print("  RB5 deg  [" + ", ".join(f"{value:7.2f}" for value in positions) + "]")

        if status[side]:
            print("  Reason:", status[side])

        counts[side] = 0

    print("-" * 75, flush=True)


# ============================================================
# MAIN TELEMETRY LOOP
# ============================================================


def run(sim, demo_fault=False):
    """Run the offline telemetry visualization."""

    bridge = RB5TelemetryBridge(sim)

    addresses = bridge.qpos_addresses

    # Confirm that none of the follower joints overlap
    # with the RB-Y1 leader joints.
    leaders = {joint for arm in sim.arms for joint in arm.leader}

    if any(leaders.intersection(ids) for ids in bridge.joint_ids.values()):
        raise ValueError("Follower mapping overlaps a leader joint.")

    # --------------------------------------------------------
    # Create independent model-aware mock telemetry sources.
    # --------------------------------------------------------

    sources = {}

    for side, addr in addresses.items():
        joint_ids = bridge.joint_ids[side]

        initial = sim.data.qpos[addr].copy()

        joint_limits = sim.model.jnt_range[joint_ids].copy()

        sources[side] = PoseMock(
            side=side,
            initial=initial,
            joint_limits=joint_limits,
        )

    print_configuration(sim, bridge)

    # --------------------------------------------------------
    # Initialize independent diagnostic states.
    # --------------------------------------------------------

    counts = dict.fromkeys(sources, 0)
    last_good = dict.fromkeys(sources, None)
    status = dict.fromkeys(sources, None)

    start = time.monotonic()
    report = start

    base_time = sim.data.time

    period = 1.0 / TELEMETRY_FREQUENCY_HZ

    # --------------------------------------------------------
    # Main visualization loop.
    # --------------------------------------------------------

    while sim.is_running():
        frame = time.monotonic()

        elapsed = frame - start

        sim.data.time = base_time + elapsed

        # Simulate an independent left-arm connection failure.
        if demo_fault:
            sources["left"].connected = not (FAULT_START_S <= elapsed < FAULT_END_S)

        # Process each follower independently.
        for side, source in sources.items():
            error, stamp = poll(
                bridge,
                side,
                source,
            )

            # Report state transitions immediately.
            if error != status[side]:
                if error:
                    print(
                        f"[{side.upper()}] HOLD | {error}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{side.upper()}] TELEMETRY OK",
                        flush=True,
                    )

                status[side] = error

            if stamp is not None:
                counts[side] += 1
                last_good[side] = stamp

        # Use the existing simulation rendering pipeline.
        # This keeps the viewer responsive during failures.
        sim.render()

        now = time.monotonic()

        # Display periodic telemetry diagnostics.
        if now - report >= DIAGNOSTIC_INTERVAL_S:
            print_diagnostics(
                sim=sim,
                addresses=addresses,
                counts=counts,
                last_good=last_good,
                status=status,
                now=now,
                report=report,
            )

            report = now

        # Maintain the requested telemetry frequency.
        processing_time = time.monotonic() - frame

        time.sleep(max(0.0, period - processing_time))


# ============================================================
# COMMAND-LINE ENTRY POINT
# ============================================================


def main():
    """Launch mock telemetry using the DASL workstation."""

    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--demo-fault",
        action="store_true",
        help="Simulate a left-arm communication failure.",
    )

    add_mount_argument(parser)
    args = parser.parse_args()
    print("Simulation mount:", args.mount)

    try:
        # Reuse the side-by-side workstation configuration
        # from our RB-Y1 teleoperation setup.
        with Simulation(
            viewer=True,
            workstation=make_workstation(args.mount),
            workstation_clearance=WORKSTATION_CLEARANCE_M,
        ) as sim:
            run(
                sim,
                demo_fault=args.demo_fault,
            )

    except KeyboardInterrupt:
        print("\nMock telemetry stopped.")


if __name__ == "__main__":
    main()
