"""Read-only left RB5 mirror for the SideBySide workstation.

Features:
    - Physical RB5 encoder visualization
    - Model-based joint angle conversion
    - Independent controller clock diagnostics
    - Communication latency monitoring
    - Preservation of the last accepted pose

No physical motion commands are issued.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from .rbpodo_telemetry import RBPodoTelemetry
from .telemetry_bridge import RB5TelemetryBridge


# ============================================================
# CONFIGURATION
# ============================================================

TELEMETRY_FREQUENCY_HZ = 50.0

DIAGNOSTIC_INTERVAL_S = 1.0

WORKSTATION_CLEARANCE_M = 0.020


# ============================================================
# DISPLAY ANGLE CONVERSION
# ============================================================


def display_pose(sample, limits):
    """Find equivalent joint angles within the MuJoCo limits."""

    # Preserve the original physical encoder measurements.
    q = np.array(
        sample.joint_positions_rad,
        dtype=float,
    )

    for i, (lo, hi) in enumerate(limits):
        if not lo <= q[i] <= hi:
            # Try one equivalent revolution.
            q[i] += 2 * np.pi if q[i] < lo else -2 * np.pi

            # Reject angles without an equivalent representation.
            if not lo <= q[i] <= hi:
                raise ValueError(f"J{i + 1} has no valid display angle")

    return replace(
        sample,
        joint_positions_rad=tuple(q),
    )


# ============================================================
# PHYSICAL TELEMETRY LOOP
# ============================================================


def run(sim, source):
    """Mirror the measured left follower into MuJoCo."""

    bridge = RB5TelemetryBridge(sim)

    ids = bridge.joint_ids["left"]

    # Ensure follower joint IDs do not overlap leader joints.
    if any(set(ids).intersection(arm.leader) for arm in sim.arms):
        raise ValueError("Left follower overlaps leader joints")

    # Retrieve actual MuJoCo model limits.
    limits = sim.model.jnt_range[ids]

    start = time.monotonic()
    report = start

    status = None
    count = 0

    period = 1.0 / TELEMETRY_FREQUENCY_HZ

    print("\n" + "=" * 65)
    print("DASL RB5 PHYSICAL TELEMETRY VIEWER")
    print("=" * 65)
    print("Follower          : LEFT RB5-850")
    print("Workstation       :", type(sim.workstation).__name__)
    print("Access            : READ ONLY")
    print("Motion commands   : DISABLED")
    print("Target frequency  : 50 Hz")
    print("Follower IDs      :", ids.tolist())
    print("=" * 65 + "\n")

    while sim.is_running():
        frame = time.monotonic()

        try:
            # ------------------------------------------------
            # READ PHYSICAL ENCODER POSITIONS
            # ------------------------------------------------

            raw = source.read()

            if raw.arm != "left":
                raise ValueError("Unexpected arm")

            # ------------------------------------------------
            # CONVERT TO DISPLAY REPRESENTATION
            # ------------------------------------------------

            pose = display_pose(
                raw,
                limits,
            )

            # ------------------------------------------------
            # VALIDATE AND APPLY TELEMETRY
            # ------------------------------------------------

            result = bridge.apply(
                pose,
                now=time.monotonic(),
            )

            if not result.valid:
                raise ValueError(", ".join(result.errors))

            count += 1

            # Track controller clock progression separately
            # from successful packet reception.
            state = (
                "LIVE"
                if source.controller_clock_advancing
                else "RECEIVING | CONTROLLER CLOCK UNVERIFIED"
            )

        except (OSError, RuntimeError, ValueError) as exc:
            # Preserve the last accepted visualization pose.
            state = f"HOLD | {exc}"

        # ----------------------------------------------------
        # COMMUNICATION STATE TRANSITIONS
        # ----------------------------------------------------

        if state != status:
            print(
                "LEFT",
                state,
                flush=True,
            )

            status = state

        # ----------------------------------------------------
        # UPDATE EXISTING MUJOCO VIEWER
        # ----------------------------------------------------

        sim.data.time = frame - start

        sim.render()

        now = time.monotonic()

        # ----------------------------------------------------
        # LIVE DIAGNOSTICS
        # ----------------------------------------------------

        if now - report >= DIAGNOSTIC_INTERVAL_S:
            frequency = count / (now - report)

            print("\n" + "-" * 70)

            print(f"LEFT | {state} | {frequency:.1f} accepted Hz")

            if state in {
                "LIVE",
                "RECEIVING | CONTROLLER CLOCK UNVERIFIED",
            }:
                print(f"Request latency  : {source.last_latency_ms:.3f} ms")

                print(
                    "Controller clock :",
                    source.controller_time,
                )

                print(
                    "Encoder deg      :",
                    np.degrees(raw.joint_positions_rad).round(3),
                )

                print(
                    "Display deg      :",
                    np.degrees(pose.joint_positions_rad).round(3),
                )

            print("-" * 70, flush=True)

            count = 0
            report = now

        # ----------------------------------------------------
        # MAINTAIN TARGET TELEMETRY FREQUENCY
        # ----------------------------------------------------

        processing_time = time.monotonic() - frame

        time.sleep(max(0.0, period - processing_time))


# ============================================================
# COMMAND-LINE ENTRY POINT
# ============================================================


def apply_snapshot(sim):
    """Apply a single recorded left sample for rendering only. Never step this sim."""
    from .telemetry import RB5Telemetry

    measured = (180.845, -54.481, -16.113, -72.225, 18.365, 97.005)
    bridge = RB5TelemetryBridge(sim)
    ids = bridge.joint_ids["left"]
    if any(set(ids).intersection(a.leader) for a in sim.arms):
        raise ValueError("Left follower overlaps leader joints")
    raw = RB5Telemetry("left", 0.0, tuple(np.deg2rad(measured)), True, 1)
    pose = display_pose(raw, sim.model.jnt_range[ids])
    # Zero is the origin of this static replay, never a live timestamp.
    result = bridge.apply(pose, now=0.0)
    if not result.valid:
        raise ValueError(", ".join(result.errors))


def show_snapshot(sim):
    """Inspect one pose with the other arm at its simulated reset pose."""
    import mujoco as mj

    apply_snapshot(sim)
    print("OFFLINE | left recorded | right simulated | V toggles camera")
    print("World flange XYZ [mm]", (sim.observe()["follower_endpoints"] * 1000).round(2))
    distances = np.array([mj.mj_geomDistance(sim.model, sim.data, a, b, 10., None)
                          for a, b in sim.pairs])
    if not distances.size or not np.isfinite(distances).all():
        raise ValueError("Missing or invalid inter-arm distances")
    gap = distances.min()
    print(f"Between arms {gap*1000:.1f} mm")
    for reason in (sim.workstation_monitor.violation(sim.data),
                   sim.arm_monitor.violation(sim.data),
                   "Inter-arm gap below 50 mm" if gap < .05 else None):
        if reason:
            print("STATIC WARNING", reason)
    while sim.is_running():
        sim.render()
        time.sleep(.02)


def main():
    """Launch the physical telemetry visualization."""


    from dasl_rb5_sim.simulation import Simulation
    from dasl_rb5_sim.scenes.connector_down import add_mount_argument, make_workstation

    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--snapshot", action="store_true",
                        help="Offline replay of one saved left pose. No controller.")
    inputs.add_argument(
        "--left-ip",
        help="IP address of the left RB5 controller.",
    )

    add_mount_argument(parser)
    args = parser.parse_args()
    print("Simulation mount:", args.mount)



    with Simulation(
        viewer=True,
        workstation=make_workstation(args.mount),
        workstation_clearance=WORKSTATION_CLEARANCE_M,
    ) as sim:
        if args.snapshot:
            show_snapshot(sim)
            return

        import rbpodo as rb
        print("Controller IP:", args.left_ip)
        # Open only the telemetry channel.
        # No command channel is created.
        channel = rb.CobotData(args.left_ip)

        source = RBPodoTelemetry(
            channel,
            arm="left",
        )

        run(
            sim,
            source,
        )


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\nPhysical telemetry viewer stopped.")
