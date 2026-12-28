"""RB-Y1 leaders drive two simulated RB5 followers in DASLWorkstation.

Same leader input, clutch gating, mapping, follower control and viewer loop as
examples/dual_cb06_ready_teleop.py (imported, not copied). The only changes are
the workstation rig (DASLWorkstation instead of ConnectorDown) and the startup
pose: each simulated follower starts from its physical arm's measured CB06 pose.

CB06 access is read-only: CobotData.request_data() only, read once per arm at
startup. Nothing is sent to the RB5 controllers and CB06 is not polled after
startup. Startup fails with an error if either arm is unavailable, stale or
invalid; the simulation home pose is never substituted.
"""
from contextlib import ExitStack
import time

import numpy as np

from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.safety.teleop_validation import validate_teleop_step

# Reused unchanged from the working example.
from dual_cb06_ready_teleop import LeaderGate, Preview

SIDES = ("left", "right")

# Same configured CB06 addresses as examples/dual_cb06_ready_teleop.py.
CB06_IPS = {"left": "10.0.2.6", "right": "10.0.2.7"}


def capture_measured_pose(bridge, model, side, ip):
    """Read one CB06 pose, read-only, and apply it to the simulated follower.

    Returns (measured_deg, display_rad, clock_status).

    clock_status is "advancing" or "unverified". The controller timestamp is
    diagnostic only: equal timestamps do not prove stale data, and a stationary
    arm may report identical encoder values. Communication, initialization,
    finiteness and bridge validation remain hard requirements.
    Raises RuntimeError on any unavailable or invalid state.
    """
    from rbpodo import CobotData

    from dasl_rb5_sim.hardware.physical_telemetry_viewer import display_pose
    from dasl_rb5_sim.hardware.rbpodo_telemetry import RBPodoTelemetry

    try:
        telemetry = RBPodoTelemetry(CobotData(ip), arm=side)
        # Two reads so the controller clock can be checked as advancing.
        telemetry.read()
        time.sleep(0.05)
        sample = telemetry.read()
    except Exception as exc:  # TimeoutError, ValueError, rbpodo errors
        raise RuntimeError(
            f"{side} CB06 ({ip}) unavailable or invalid: {exc}"
        ) from exc

    clock_status = (
        "advancing" if telemetry.controller_clock_advancing else "unverified"
    )

    measured_deg = telemetry.measured_deg.copy()
    measured_rad = np.asarray(sample.joint_positions_rad, dtype=float)

    # Equivalent-revolution mapping into the MuJoCo joint range. Raises if a
    # joint has no equivalent inside the range; never clips.
    try:
        pose = display_pose(sample, model.jnt_range[bridge.joint_ids[side]])
    except ValueError as exc:
        raise RuntimeError(f"{side} CB06 pose not representable: {exc}") from exc

    # Verify the mapping only changed representation, not the physical angle.
    display_rad = np.asarray(pose.joint_positions_rad, dtype=float)
    if not (np.allclose(np.cos(display_rad), np.cos(measured_rad))
            and np.allclose(np.sin(display_rad), np.sin(measured_rad))):
        raise RuntimeError(f"{side} display mapping changed the physical angle")

    result = bridge.apply(pose, now=time.monotonic())
    if not result.valid:
        raise RuntimeError(f"{side} CB06 pose rejected: {result.errors}")

    print(
        f"{side.upper()} CB06 mode: {telemetry.controller_mode} | "
        f"controller clock: {clock_status} | "
        f"measured (deg): {measured_deg.round(3)}",
        flush=True,
    )
    return measured_deg, display_rad, clock_status


def run():
    import mujoco as mj

    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim.simulation import Simulation
    from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
    from dasl_rb5_sim.inputs.leader_hardware import (
        HardwareLeaderSource,
        DEFAULT_PORT,
    )
    from dasl_rb5_sim.inputs.rby1 import api

    rig = DASLWorkstation()
    print("===== DASL WORKSTATION TELEOPERATION =====")
    print("Rig: DASLWorkstation")
    print("CB06: read-only, startup only. RB5 transmission: DISABLED.")

    with ExitStack() as stack:
        sim = Simulation(
            viewer=True,
            workstation=rig,
            workstation_clearance=0.020,
        )
        bridge = RB5TelemetryBridge(sim)
        model = sim.model
        trial = mj.MjData(model)

        arms = {arm.side: arm for arm in sim.arms}
        addresses = bridge.qpos_addresses
        leader_ids = {
            side: np.asarray(arms[side].leader, dtype=int) for side in SIDES
        }
        gates = {
            side: LeaderGate(model, leader_ids[side], side=side)
            for side in SIDES
        }

        # Capture both measured poses before any leader input is accepted.
        # Each follower is initialized independently from its own arm.
        sim_q = {}
        measured = {}
        for side in SIDES:
            measured[side], sim_q[side], _clock = capture_measured_pose(
                bridge, model, side, CB06_IPS[side]
            )
        mj.mj_forward(model, sim.data)

        # Build clutch state only after the simulated followers are placed,
        # so the first clutch anchor is the measured pose.
        controllers = {side: Preview(rig, side) for side in SIDES}
        print("Mounting rotations:")
        for side in SIDES:
            print(side, np.round(controllers[side].R, 4), sep="\n")

        tcp_model = RB5Model(np.zeros(3))  # MuJoCo flange, as in the working example
        for side in SIDES:
            tcp_mm = tcp_model.tcp(np.degrees(sim_q[side]))[0]
            print(
                f"{side.upper()} INITIAL: measured deg {measured[side].round(3)}",
                f"| simulated deg {np.degrees(sim_q[side]).round(3)}",
                f"| simulated TCP mm {np.round(tcp_mm, 1)}",
                flush=True,
            )

        if api.read_latency_timer(DEFAULT_PORT) != (
            controllers["left"].settings.leader.required_latency_timer_ms
        ):
            raise RuntimeError("Check RB-Y1 USB latency timer")

        leader = stack.enter_context(HardwareLeaderSource(DEFAULT_PORT))
        leader.wait_first_frame(2.0)

        period = controllers["left"].settings.servo.period_s
        previous_seq = -1
        last_status = {}
        next_report = 0.0
        opened = False

        while not opened or sim.is_running():
            tick = time.monotonic()
            frame = leader.latest()
            if frame.seq < previous_seq:
                raise RuntimeError("RB-Y1 sequence went backwards")
            previous_seq = frame.seq

            measurements = {
                "left": (np.asarray(frame.q[0], dtype=float), int(frame.raw_left)),
                "right": (np.asarray(frame.q[1], dtype=float), int(frame.raw_right)),
            }

            for side in SIDES:
                sim.data.qpos[addresses[side]] = sim_q[side]

            for side in SIDES:
                angles, raw = measurements[side]
                issue = gates[side].check(angles, raw)

                if issue is None:
                    sim.data.qpos[model.jnt_qposadr[leader_ids[side]]] = angles

                if issue:
                    controllers[side] = Preview(rig, side)
                    status = (side, "HOLD", issue)
                    if last_status.get(side) != status:
                        print(*status, sep=" | ", flush=True)
                        last_status[side] = status
                    continue

                mj.mj_forward(model, sim.data)

                preview = controllers[side]
                q = np.degrees(sim_q[side])
                p, goal, step, reasons = preview.update(q, angles, raw)

                accepted = None
                if preview.dq is not None and not reasons:
                    trial.qpos[:] = sim.data.qpos
                    trial.qpos[addresses[side]] += np.radians(preview.dq)
                    accepted, reason = validate_teleop_step(
                        sim,
                        trial,
                        addresses,
                        side,
                        np.radians(preview.dq),
                        bridge.joint_ids,
                    )
                    if reason is not None:
                        reasons.append(reason)

                if reasons:
                    if preview.planner is not None:
                        preview.planner.hold()
                elif preview.engaged and preview.dq is not None:
                    preview.planner.apply(preview.proposal)
                    sim_q[side] = accepted.copy()

                sim.data.qpos[addresses[side]] = sim_q[side]

                # Requested: leader-driven base-frame target.
                # Achieved: TCP of the simulated joints after this cycle.
                achieved = preview.robot.tcp(np.degrees(sim_q[side]))[0]
                status = (side, "PRESSED" if preview.engaged else "RELEASED",
                          tuple(reasons))
                if status != last_status.get(side) or (
                    preview.engaged and tick >= next_report
                ):
                    print(
                        side.upper(),
                        "FOLLOW" if not reasons else "BLOCKED",
                        "| clutch", preview.engaged,
                        "| requested TCP mm", np.round(goal, 1),
                        "| achieved TCP mm", np.round(achieved, 1),
                        "| reasons", reasons,
                        flush=True,
                    )
                    last_status[side] = status

            mj.mj_forward(model, sim.data)

            if not opened:
                stack.enter_context(sim)
                opened = True

            sim.render()

            if tick >= next_report:
                next_report = tick + 0.5

            time.sleep(max(0.0, period - (time.monotonic() - tick)))


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        # The ExitStack in run() has already closed the viewer and leader.
        # CobotData has no close method; the read-only handles are dropped.
        print("\nStopped by Ctrl+C. No RB5 commands were sent.", flush=True)
