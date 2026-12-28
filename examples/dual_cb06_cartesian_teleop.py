"""Physical Cartesian teleoperation using Taeuk's RB5 backend."""

import time
import numpy as np
import mujoco as mj
import rbpodo as rb

from dual_cb06_leader_motion import IPS, L, read_pair
from dual_cb06_live_shadow import LeaderGate

from dasl_rb5_sim._teleop.rb5 import RB5
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx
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


SPEED_MM_S = 5.0
TRAVEL_MM = 10.0
LEAD_MM = 0.4


def clip(v, limit):
    return v * min(
        1., limit / max(np.linalg.norm(v), 1e-12)
    )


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
    settings.mapping.frame_yaw_deg = 0.

    period = settings.servo.period_s

    rig = DASLWorkstation()

    sim = Simulation(
        workstation=rig,
        workstation_clearance=0.020,
    )

    bridge = RB5TelemetryBridge(sim)
    trial = mj.MjData(sim.model)

    watch = Watch(settings.safety)

    gates = {
        a.side: LeaderGate(
            sim.model,
            np.asarray(a.leader, dtype=int),
            side=a.side,
        )
        for a in sim.arms
    }

    # Reuse Taeuk's original physical hardware backend.
    backends = {
        s: RB5(ip, settings.servo)
        for s, ip in IPS.items()
    }

    channels = {
        s: b.data
        for s, b in backends.items()
    }

    models = {}
    biases = {}
    rpy = {}

    streaming = None

    def fk(s, q):
        return models[s].tcp(q)[0] + biases[s]

    def validate(q, side, dq):
        """Validate actual and predicted follower geometry."""

        for s in IPS:
            v = cb06_to_simulation_radians(q[s])

            sim.data.qpos[
                bridge.qpos_addresses[s]
            ] = v

            limits = sim.model.jnt_range[
                bridge.joint_ids[s]
            ]

            if (
                np.any(v < limits[:, 0])
                or np.any(v > limits[:, 1])
            ):
                raise RuntimeError(f"{s}: display limit")

            reason = watch.stop_reason(
                watch.margins(q[s], models[s])
            )

            if reason:
                raise RuntimeError(f"{s}: {reason}")

        mj.mj_forward(sim.model, sim.data)

        for fraction in np.linspace(0., 1., 6):
            candidate = q[side] + fraction * dq

            reason = watch.stop_reason(
                watch.margins(
                    candidate,
                    models[side],
                )
            )

            if reason:
                raise RuntimeError(reason)

            if (
                np.linalg.norm(
                    fk(side, candidate) - fk(side, home[side])
                ) > TRAVEL_MM
                or max(abs(candidate - home[side])) > 3.
            ):
                raise RuntimeError(
                    "First-session motion envelope reached"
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

    def stop_active(s):
        """Request a controller stop and verify idle feedback."""

        b = backends[s]

        b.robot.enable_waiting_ack(b.rc)

        result = b.robot.task_stop(
            b.rc,
            timeout=0.5,
            return_on_error=True,
        )

        if result.type() != rb.ReturnType.Success:
            raise RuntimeError("Stop not acknowledged")

        deadline = time.monotonic() + 3.0

        while time.monotonic() < deadline:
            q, states = read_pair(channels, active=s)

            if all(v == 1 for v in states.values()):
                return q

            time.sleep(0.02)

        raise RuntimeError("Both controllers not idle")

    try:
        # Use the current physical positions.
        # No automatic move to Taeuk's tabletop ready pose.
        home, _ = read_pair(channels)

        for s, b in backends.items():
            if b.error_text():
                raise RuntimeError(
                    f"{s}: controller errors before start"
                )

            if b.reports_simulation() or b.is_moving():
                raise RuntimeError(
                    f"{s}: not real and idle"
                )

            # Read actual configured TCP geometry.
            offset, rotation_offset = b.tcp_offset()

            if (
                not np.isfinite(offset).all()
                or not np.isfinite(rotation_offset)
                or rotation_offset > 0.01
            ):
                raise RuntimeError(
                    f"{s}: unsupported TCP orientation offset"
                )

            models[s] = RB5Model(offset)

            controller = b.fk_tcp(home[s])

            if (
                controller is None
                or not np.isfinite(controller).all()
            ):
                raise RuntimeError(
                    f"{s}: controller FK failed"
                )

            p, R = models[s].tcp(home[s])

            bias = controller[:3] - p

            if (
                np.linalg.norm(bias)
                > settings.safety.max_fk_error_mm
            ):
                raise RuntimeError(
                    f"{s}: DH/TCP mismatch {bias}"
                )

            if (
                np.linalg.norm(
                    rot_zyx(*controller[3:]) - R
                ) > 0.025
            ):
                raise RuntimeError(
                    f"{s}: controller FK orientation mismatch"
                )

            biases[s] = bias
            rpy[s] = controller[3:].copy()

            print(
                s.upper(),
                "\nMeasured joints:", home[s].round(3),
                "\nTCP offset:", offset.round(3),
                "\nFK error:", np.linalg.norm(bias).round(3),
            )

        for s in IPS:
            validate(home, s, np.zeros(6))

        print(
            "\n===== DASL PHYSICAL CARTESIAN TELEOP ====="
            "\nBackend: Taeuk RB5"
            "\nCommand: move_servo_l"
            "\nControl frequency: 50 Hz"
            "\nAutomatic ready-pose movement: DISABLED"
        )

        if input(
            "Confirm actual pendant poses and approved "
            "safeguarded cell. Type ARM: "
        ) != "ARM":
            return

        current, _ = read_pair(channels)

        if any(
            max(abs(current[s] - home[s])) > 0.05
            for s in IPS
        ):
            raise RuntimeError(
                "Starting pose changed during preflight"
            )

        with HardwareLeaderSource() as leader:
            leader.wait_first_frame(2.)

            hands = {}
            goals = {}

            seq = None
            last_send = None
            previous_target = None
            progress = time.monotonic()
            progress_q = None

            print(
                "\nCARTESIAN TELEOP ACTIVE"
                "\nHold either clutch and move its leader."
                "\nRelease clutch to stop."
                "\nCtrl+C to exit.",
                flush=True,
            )

            while True:
                start = time.monotonic()

                if (
                    last_send is not None
                    and start - last_send
                    > settings.safety.max_gap_s
                ):
                    raise RuntimeError(
                        "Servo cycle deadline missed"
                    )

                q, _ = read_pair(
                    channels,
                    active=streaming,
                )

                frame = leader.latest()

                raw = {
                    "left": int(frame.raw_left),
                    "right": int(frame.raw_right),
                }

                pressed = {
                    s: bool(raw[s] & 256)
                    for s in IPS
                }

                if sum(pressed.values()) > 1:
                    raise RuntimeError(
                        "One active arm per streaming segment"
                    )

                if streaming is not None:
                    other = (
                        "right"
                        if streaming == "left"
                        else "left"
                    )

                    if max(abs(
                        q[other] - inactive_anchor
                    )) > 0.1:
                        raise RuntimeError(
                            "Inactive follower moved"
                        )

                # Update both independent leader mappings.
                if frame.seq != seq:
                    if seq is not None and frame.seq < seq:
                        raise RuntimeError(
                            "Leader sequence reset"
                        )

                    seq = frame.seq

                    for i, s in enumerate(IPS):
                        angle = frame.q[i]

                        issue = gates[s].check(
                            angle, raw[s]
                        )

                        if issue:
                            raise RuntimeError(
                                f"{s}: {issue}"
                            )

                        if not pressed[s]:
                            hands.pop(s, None)
                            goals.pop(s, None)
                            continue

                        if s not in hands:
                            p = fk(s, q[s])

                            hands[s] = MountedLeader(
                                VirtualRBY1Arm(
                                    s, settings, p.copy()
                                ),
                                p.copy(),
                                rig.rotation(s),
                                leader_to_world=L,
                            )

                            hands[s].update(
                                angle,
                                raw[s] & ~0xff00,
                            )

                        goals[s] = hands[s].update(
                            angle, raw[s]
                        )

                        if not np.isfinite(goals[s]).all():
                            raise RuntimeError(
                                "Invalid leader target"
                            )

                # Release the clutch: stop the active servo stream.
                if (
                    streaming is not None
                    and not pressed[streaming]
                ):
                    stop_active(streaming)

                    streaming = None
                    last_send = None
                    previous_target = None

                    hands.clear()
                    goals.clear()

                    print(
                        "HOLD; release both clutches before next press",
                        flush=True,
                    )

                    if any(pressed.values()):
                        raise RuntimeError(
                            "Release both clutches"
                        )

                    continue

                selected = next(
                    (
                        s for s in IPS
                        if pressed[s]
                        and s in hands
                        and hands[s].clutch.engaged
                    ),
                    None,
                )

                if selected is None:
                    time.sleep(0.005)
                    continue

                s = selected

                measured = fk(s, q[s])

                if streaming is None:
                    other = (
                        "right" if s == "left" else "left"
                    )

                    if (
                        np.linalg.norm(goals[s] - measured)
                        < 0.3
                    ):
                        time.sleep(0.005)
                        continue

                    validate(q, s, np.zeros(6))

                    backends[s].begin_streaming()

                    streaming = s

                    # Start the timed loop after stream setup.
                    start = time.monotonic()

                    refreshed, _ = read_pair(
                        channels,
                        active=s,
                    )

                    if any(
                        max(abs(refreshed[a] - q[a])) > 0.05
                        for a in IPS
                    ):
                        raise RuntimeError(
                            "Pose changed during servo startup"
                        )

                    q = refreshed
                    measured = fk(s, q[s])

                    inactive_anchor = q[other].copy()
                    previous_target = measured.copy()

                    progress_q = q[s].copy()
                    progress = time.monotonic()

                    print(
                        s.upper(),
                        "CARTESIAN STREAM START",
                        flush=True,
                    )

                else:
                    if s != streaming:
                        raise RuntimeError(
                            "Active arm changed"
                        )

                    backends[s].check_errors()

                # Continuous position target, bounded by actual feedback.
                scale, _ = watch.speed_scale(
                    q[s],
                    models[s],
                )

                delta = clip(
                    goals[s] - previous_target,
                    SPEED_MM_S * period * scale,
                )

                requested = previous_target + delta

                requested = measured + clip(
                    requested - measured,
                    LEAD_MM,
                )

                dq = models[s].predict(
                    q[s],
                    requested - measured,
                    dyaw_deg=0.,
                )

                if (
                    not np.isfinite(dq).all()
                    or max(abs(dq)) > 0.12
                ):
                    raise RuntimeError(
                        "Predicted servo lead exceeds joint limit"
                    )

                validate(q, s, dq)

                # Confirm the clutch is still held before transmission.
                latest = leader.latest()

                if (
                    latest.seq < seq
                    or not (
                        int(getattr(latest, "raw_" + s)) & 256
                    )
                ):
                    raise RuntimeError(
                        "Clutch released before send"
                    )

                if int(
                    getattr(latest, "raw_" + other)
                ) & 256:
                    raise RuntimeError(
                        "Other clutch pressed"
                    )

                now = time.monotonic()

                if (
                    last_send is not None
                    and now - last_send
                    > settings.safety.max_gap_s
                ):
                    raise RuntimeError(
                        "Missed servo deadline before transmission"
                    )

                if now - start > period:
                    raise RuntimeError(
                        "Planning exceeded the 20 ms cycle budget"
                    )

                # EXACT BACKEND USED BY TAEUK'S PHYSICAL TELEOP.
                # Internally calls move_servo_l().
                backends[s].send_servo(
                    requested,
                    rpy[s],
                )

                last_send = time.monotonic()

                previous_target = requested.copy()

                if (
                    np.linalg.norm(
                        fk(s, q[s]) - fk(s, progress_q)
                    ) > 0.2
                ):
                    print(
                        s.upper(),
                        "feedback TCP travel:",
                        np.linalg.norm(
                            fk(s, q[s]) - fk(s, home[s])
                        ).round(2),
                        "mm",
                        flush=True,
                    )

                    progress_q = q[s].copy()
                    progress = last_send

                elif (
                    np.linalg.norm(requested - measured) > 0.25
                    and last_send - progress > 2.
                ):
                    raise RuntimeError(
                        "No encoder progress during requested motion"
                    )

                time.sleep(
                    max(
                        0.,
                        start + period - time.monotonic(),
                    )
                )

    except KeyboardInterrupt:
        print("Stopping teleoperation")

    finally:
        if streaming is not None:
            try:
                stop_active(streaming)

            except Exception as exc:
                print(
                    "STOP NOT CONFIRMED; use physical stop system:",
                    exc,
                    flush=True,
                )

        sim.close()


if __name__ == "__main__":
    main()
