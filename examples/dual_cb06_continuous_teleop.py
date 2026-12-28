"""Continuous physical RB-Y1 to RB5 teleoperation."""

import time
import numpy as np
import mujoco as mj
import rbpodo as rb

from dual_cb06_leader_motion import IPS, L, read_pair
from dual_cb06_live_shadow import LeaderGate

from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim._teleop.kinematics import RB5Model
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.inputs.leader_hardware import HardwareLeaderSource
from dasl_rb5_sim.hardware.joint_coordinates import cb06_to_simulation_radians
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.safety.teleop_validation import validate_teleop_step
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.paths import REPO


# Initial supervised physical teleoperation limits.
STEP_MM = 1.0
STEP_DEG = 0.25
ENVELOPE_MM = 15.0
ENVELOPE_DEG = 3.0


def main():
    raise SystemExit(
        "DISABLED: this legacy script can move the physical RB5 without the "
        "shared safety gate. Use examples/dual_cb06_cartesian_async.py, which "
        "keeps transmission off by default. Source kept for reference only."
    )
    settings, _ = load_settings(
        REPO / "configs/real.yaml",
        real=True,
    )

    settings.mapping.lock_azimuth = False
    settings.mapping.frame_yaw_deg = 0.0

    rig = DASLWorkstation()
    model = RB5Model(np.zeros(3))
    watch = Watch(settings.safety)

    sim = Simulation(
        workstation=rig,
        workstation_clearance=0.020,
    )

    bridge = RB5TelemetryBridge(sim)
    trial = mj.MjData(sim.model)

    gates = {
        a.side: LeaderGate(
            sim.model,
            np.asarray(a.leader, dtype=int),
            side=a.side,
        )
        for a in sim.arms
    }

    channels = {
        s: rb.CobotData(ip)
        for s, ip in IPS.items()
    }

    robots, rc = {}, {}
    hands, goals = {}, {}

    last_seq = None

    def p(q):
        return model.tcp(q)[0]

    def validate(q, side, dq):
        """Reuse the existing simulation safety monitors."""

        for s in IPS:
            sim.data.qpos[
                bridge.qpos_addresses[s]
            ] = cb06_to_simulation_radians(q[s])

            limits = sim.model.jnt_range[
                bridge.joint_ids[s]
            ]

            v = sim.data.qpos[
                bridge.qpos_addresses[s]
            ]

            if (
                np.any(v < limits[:, 0])
                or np.any(v > limits[:, 1])
            ):
                raise RuntimeError(f"{s}: display joint limit")

            reason = watch.stop_reason(
                watch.margins(q[s], model)
            )

            if reason:
                raise RuntimeError(f"{s}: {reason}")

        mj.mj_forward(sim.model, sim.data)

        for fraction in np.linspace(0, 1, 6):
            v = q[side] + fraction * dq

            reason = watch.stop_reason(
                watch.margins(v, model)
            )

            if reason:
                raise RuntimeError(f"{side}: {reason}")

            if (
                np.linalg.norm(
                    p(v) - p(home[side])
                ) > ENVELOPE_MM
                or max(abs(v - home[side])) > ENVELOPE_DEG
            ):
                raise RuntimeError(
                    f"{side}: commissioning envelope reached"
                )

        accepted, reason = validate_teleop_step(
            sim,
            trial,
            bridge.qpos_addresses,
            side,
            np.radians(dq),
            bridge.joint_ids,
            max_step_deg=0.05,
        )

        if accepted is None:
            raise RuntimeError(reason)

    def inputs(leader, q):
        """Independent clutch-relative leader mapping."""

        nonlocal last_seq

        frame = leader.latest()

        raw = {
            "left": int(frame.raw_left),
            "right": int(frame.raw_right),
        }

        pressed = {
            s: bool(raw[s] & 256)
            for s in IPS
        }

        if frame.seq == last_seq:
            return pressed

        if last_seq is not None and frame.seq < last_seq:
            raise RuntimeError("Leader sequence reset")

        last_seq = frame.seq

        for i, s in enumerate(IPS):
            angles = frame.q[i]

            issue = gates[s].check(angles, raw[s])

            if issue:
                raise RuntimeError(f"{s}: {issue}")

            # Release: discard the previous clutch reference.
            if not pressed[s]:
                hands.pop(s, None)
                goals[s] = p(q[s])
                continue

            # New clutch press: anchor to actual follower pose.
            if s not in hands:
                start = p(q[s])

                hand = MountedLeader(
                    VirtualRBY1Arm(
                        s, settings, start.copy()
                    ),
                    start.copy(),
                    rig.rotation(s),
                    leader_to_world=L,
                )

                # The gate already observed a released clutch.
                hand.update(
                    angles,
                    raw[s] & ~0xff00,
                )

                hands[s] = hand

            hand = hands[s]

            goals[s] = hand.update(angles, raw[s])

            if not np.isfinite(goals[s]).all():
                raise RuntimeError("Invalid leader position")

        return pressed

    def stop_both():
        """Request a software stop on both controllers."""

        ok = True

        for s in robots:
            try:
                result = robots[s].task_stop(
                    rc[s],
                    timeout=0.5,
                    return_on_error=True,
                )

                if result.type() != rb.ReturnType.Success:
                    print(f"{s}: stop not acknowledged")
                    ok = False

            except Exception as exc:
                print(f"{s}: stop request failed: {exc}")
                ok = False

        return ok

    def check_idle():
        for s in IPS:
            ret, state = robots[s].get_robot_state(
                rc[s],
                timeout=0.5,
            )

            if (
                ret.type() != rb.ReturnType.Success
                or state != rb.RobotState.Idle
            ):
                raise RuntimeError(f"{s}: not idle")

            rc[s].error().throw_if_not_empty()
            rc[s].clear()

    def rearm(leader, active):
        """Stop on clutch release during motion."""

        if not stop_both():
            raise RuntimeError(
                "Unacknowledged stop; use physical stop system"
            )

        deadline = time.monotonic() + 8.0

        while time.monotonic() < deadline:
            q, states = read_pair(
                channels,
                active=active,
            )

            if all(v == 1 for v in states.values()):
                q, _ = read_pair(channels)

                check_idle()

                for s in IPS:
                    validate(q, s, np.zeros(6))

                print(
                    "Both stopped. Release both clutches to re-arm.",
                    flush=True,
                )

                hands.clear()
                goals.clear()

                while time.monotonic() < deadline:
                    frame = leader.latest()

                    if (
                        not frame.clutch_left
                        and not frame.clutch_right
                    ):
                        return

                    time.sleep(0.02)

                break

            time.sleep(0.02)

        raise RuntimeError("Stop/re-arm timeout")

    try:
        # Read actual current poses. No simulated J5 override.
        home, _ = read_pair(channels)

        print("===== DASL CONTINUOUS PHYSICAL TELEOP =====")

        for s in IPS:
            print(s.upper(), home[s].round(3))
            validate(home, s, np.zeros(6))

        if input(
            "Confirm actual pendant poses and safeguarded cell. "
            "Type ARM: "
        ) != "ARM":
            return

        for s, ip in IPS.items():
            robots[s] = rb.Cobot(ip)
            rc[s] = rb.ResponseCollector()

        check_idle()

        armed_q, _ = read_pair(channels)

        if any(
            max(abs(armed_q[s] - home[s])) > 0.05
            for s in IPS
        ):
            raise RuntimeError("Starting pose changed")

        with HardwareLeaderSource() as leader:
            leader.wait_first_frame(2.0)

            if any(inputs(leader, armed_q).values()):
                raise RuntimeError(
                    "Both clutches must be released"
                )

            print(
                "\nPHYSICAL TELEOP ACTIVE\n"
                "Hold leader clutch and move.\n"
                "Release clutch to hold.\n"
                "Ctrl+C to stop both controllers.\n",
                flush=True,
            )

            order = list(IPS)

            # Continuous control loop.
            while True:
                q, _ = read_pair(channels)

                pressed = inputs(leader, q)
                chosen = None

                for s in order:
                    if (
                        not pressed[s]
                        or s not in hands
                        or not hands[s].clutch.engaged
                    ):
                        continue

                    dp = goals[s] - p(q[s])

                    distance = float(np.linalg.norm(dp))

                    if distance < 0.3:
                        continue

                    dp *= min(1., STEP_MM / distance)

                    dq = model.predict(
                        q[s],
                        dp,
                        dyaw_deg=0.,
                    )

                    if not np.isfinite(dq).all():
                        raise RuntimeError("Invalid IK")

                    biggest = max(abs(dq))

                    if biggest < 0.02:
                        continue

                    dq *= min(1., STEP_DEG / biggest)

                    chosen = (s, dq)
                    break

                if chosen is None:
                    time.sleep(0.01)
                    continue

                side, dq = chosen

                selected_hand = hands[side]

                other = (
                    "right" if side == "left" else "left"
                )

                check_idle()

                q0, _ = read_pair(channels)

                if any(
                    max(abs(q0[s] - q[s])) > 0.05
                    for s in IPS
                ):
                    raise RuntimeError(
                        "Unexpected follower motion"
                    )

                validate(q0, side, dq)

                pressed = inputs(leader, q0)

                if (
                    not pressed[side]
                    or hands.get(side) is not selected_hand
                    or not selected_hand.clutch.engaged
                    or np.dot(
                        goals[side] - p(q0[side]),
                        p(q0[side] + dq) - p(q0[side]),
                    ) <= 0
                ):
                    continue

                target = q0[side] + dq

                scale, _ = watch.speed_scale(
                    target,
                    model,
                )

                # Use the already verified native CB06 command API.
                result = robots[side].move_j(
                    rc[side],
                    target,
                    2.0 * scale,
                    5.0 * scale,
                    timeout=0.5,
                    return_on_err=True,
                )

                if result.type() != rb.ReturnType.Success:
                    raise RuntimeError(f"{side}: move_j failed")

                rc[side].error().throw_if_not_empty()
                rc[side].clear()

                deadline = time.monotonic() + 8
                completed = False

                while time.monotonic() < deadline:
                    actual, states = read_pair(
                        channels,
                        active=side,
                    )

                    pressed = inputs(leader, actual)

                    if max(abs(
                        actual[other] - q0[other]
                    )) > 0.1:
                        raise RuntimeError(
                            "Inactive arm moved"
                        )

                    if (
                        np.any(
                            actual[side]
                            < np.minimum(q0[side], target) - 0.1
                        )
                        or np.any(
                            actual[side]
                            > np.maximum(q0[side], target) + 0.1
                        )
                    ):
                        raise RuntimeError(
                            "Motion exceeded command envelope"
                        )

                    validate(
                        actual,
                        side,
                        np.zeros(6),
                    )

                    delta = actual[side] - q0[side]

                    if (
                        states[side] == 1
                        and max(abs(
                            actual[side] - target
                        )) <= 0.05
                        and max(abs(delta)) >= 0.5 * max(abs(dq))
                    ):
                        distance = np.linalg.norm(
                            p(actual[side]) - p(home[side])
                        )

                        print(
                            f"{side.upper()} | "
                            f"feedback delta {delta.round(3)} deg | "
                            f"modeled displacement {distance:.2f} mm",
                            flush=True,
                        )

                        completed = True
                        break

                    if not pressed[side]:
                        rearm(leader, side)
                        completed = True
                        break

                    time.sleep(0.02)

                if not completed:
                    raise RuntimeError(
                        "Motion completion timeout"
                    )

                # Alternate arms when both clutches are held.
                order = [other, side]

    except KeyboardInterrupt:
        print("Stopping both controllers", flush=True)

    finally:
        if robots:
            stopped = stop_both()

            if stopped:
                deadline = time.monotonic() + 3.0

                while time.monotonic() < deadline:
                    try:
                        states = [
                            robots[s].get_robot_state(
                                rc[s], timeout=0.5
                            )
                            for s in robots
                        ]

                        if all(
                            ret.type() == rb.ReturnType.Success
                            and state == rb.RobotState.Idle
                            for ret, state in states
                        ):
                            break

                    except Exception:
                        stopped = False
                        break

                    time.sleep(0.05)

                else:
                    stopped = False

            if not stopped:
                print(
                    "STOP NOT CONFIRMED: use the physical stop system.",
                    flush=True,
                )

        sim.close()


if __name__ == "__main__":
    main()
