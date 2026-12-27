"""Supervised physical RB-Y1 to RB5 leader-following test."""

import time
import mujoco as mj
import numpy as np
import rbpodo as rb

from dasl_rb5_sim.safety.dual_envelope import LeaderGate

from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim._teleop.kinematics import RB5Model
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.inputs.leader_hardware import HardwareLeaderSource
from dasl_rb5_sim.hardware.joint_coordinates import (
    cb06_to_simulation_radians,
)
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.safety.teleop_validation import validate_teleop_step
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.hardware.cb06_health import controller_state_reasons


IPS = {
    "left": "10.0.2.6",
    "right": "10.0.2.7",
}

# Starting references from our successful physical movement test.
EXPECTED = {
    "left": np.array([
        197.750, -48.307, -87.738,
        -20.103, 18.467, 238.404,
    ]),
    "right": np.array([
        157.450, 67.016, 90.168,
        340.540, 161.888, -165.301,
    ]),
}

# Our validated leader-to-workstation transformation.
L = np.array([
    [0., 1., 0.],
    [-1., 0., 0.],
    [0., 0., 1.],
])


def read_pair(channels, active=None):
    """Read and validate both physical controllers."""

    q, states = {}, {}
    started = time.monotonic()

    for side, channel in channels.items():
        packet = channel.request_data(0.05)

        if packet is None:
            raise RuntimeError(f"{side}: telemetry timeout")

        d = packet.sdata
        state = int(d.robot_state)

        state_reasons = controller_state_reasons(d)

        speed = float(d.default_speed)

        if (
            state_reasons
            or not 0 < speed <= 0.100001
            or state not in ((1, 3) if side == active else (1,))
        ):
            raise RuntimeError(
                f"{side}: controller not ready; "
                f"state={state}, reasons={state_reasons}, speed={speed}"
            )

        measured = np.asarray(
            d.jnt_ang, dtype=float
        ).reshape(-1).copy()

        reference = np.asarray(
            d.jnt_ref, dtype=float
        ).reshape(-1).copy()

        if (
            measured.shape != (6,)
            or reference.shape != (6,)
            or not np.isfinite(measured).all()
            or not np.isfinite(reference).all()
            or max(abs(measured - reference))
            > (0.5 if side == active else 0.1)
        ):
            raise RuntimeError(f"{side}: invalid tracking feedback")

        q[side], states[side] = measured, state

    if time.monotonic() - started > 0.15:
        raise RuntimeError("Slow paired telemetry read")

    return q, states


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
    robot = RB5Model(np.zeros(3))
    watch = Watch(settings.safety)

    sim = Simulation(
        workstation=rig,
        workstation_clearance=0.020,
    )

    bridge = RB5TelemetryBridge(sim)
    trial = mj.MjData(sim.model)

    ids = {
        a.side: np.asarray(a.leader, dtype=int)
        for a in sim.arms
    }

    gates = {
        s: LeaderGate(sim.model, ids[s], side=s)
        for s in IPS
    }

    channels = {
        s: rb.CobotData(ip)
        for s, ip in IPS.items()
    }

    robots, rc = {}, {}

    def validate(q, side, dq):
        """Check measured geometry and the proposed joint path."""

        for s in IPS:
            sim.data.qpos[
                bridge.qpos_addresses[s]
            ] = cb06_to_simulation_radians(q[s])

            reason = watch.stop_reason(
                watch.margins(q[s], robot)
            )

            if reason:
                raise RuntimeError(f"{s}: {reason}")

        mj.mj_forward(sim.model, sim.data)

        for fraction in np.linspace(0, 1, 6):
            reason = watch.stop_reason(
                watch.margins(
                    q[side] + fraction * dq,
                    robot,
                )
            )

            if reason:
                raise RuntimeError(f"{side}: {reason}")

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

    def leader_state(leader):
        """Read both leaders using our existing joint-limit gates."""

        f = leader.latest()

        raw = {
            "left": int(f.raw_left),
            "right": int(f.raw_right),
        }

        angles = {
            "left": f.q[0],
            "right": f.q[1],
        }

        pressed = {}

        for s in IPS:
            issue = gates[s].check(angles[s], raw[s])

            if issue:
                raise RuntimeError(f"{s}: {issue}")

            pressed[s] = bool(raw[s] & 256)

        return f, angles, raw, pressed

    def capture(leader, side, other, q):
        """Convert actual leader displacement into joint motion."""

        start, _ = robot.tcp(q[side])

        def new_hand():
            return MountedLeader(
                VirtualRBY1Arm(
                    side, settings, start.copy()
                ),
                start.copy(),
                rig.rotation(side),
                leader_to_world=L,
            )

        hand = new_hand()
        deadline = time.monotonic() + 30
        last_seq = None
        released = False

        print(
            f"\nRelease both clutches. "
            f"Then hold {side.upper()} and move slowly.",
            flush=True,
        )

        while time.monotonic() < deadline:
            f, angles, raw, pressed = leader_state(leader)

            if f.seq == last_seq:
                time.sleep(0.005)
                continue

            last_seq = f.seq

            if pressed[other]:
                raise RuntimeError(
                    "Only the selected clutch may be pressed"
                )

            if not pressed[side]:
                released = True
                hand = new_hand()

            goal = hand.update(angles[side], raw[side])

            if released and pressed[side] and hand.clutch.engaged:
                dp = goal - start
                distance = float(np.linalg.norm(dp))

                if not np.isfinite(distance):
                    raise RuntimeError("Invalid leader target")

                if distance >= 1.0:
                    # Bound the first Cartesian movement to 1 mm.
                    dp *= min(1., 1.0 / distance)

                    # Translation only. Keep wrist orientation fixed.
                    dq = robot.predict(
                        q[side], dp, dyaw_deg=0.
                    )

                    if (
                        not np.isfinite(dq).all()
                        or max(abs(dq)) < 0.01
                    ):
                        raise RuntimeError("Invalid predicted motion")

                    # Preserve the joint-step cap used during commissioning.
                    dq *= min(1., 0.25 / max(abs(dq)))

                    return dq

            time.sleep(0.005)

        raise RuntimeError("Leader movement capture timed out")

    try:
        current, _ = read_pair(channels)

        print("===== DASL PHYSICAL LEADER FOLLOWING =====")

        for s in IPS:
            print(s.upper(), current[s].round(3))

            if max(abs(current[s] - EXPECTED[s])) > 0.1:
                raise RuntimeError(
                    f"{s}: pose changed from verified starting pose"
                )

            validate(current, s, np.zeros(6))

        if input(
            "Confirm clear safeguarded cell and pendant poses. "
            "Type ARM: "
        ) != "ARM":
            return

        for s, ip in IPS.items():
            robots[s] = rb.Cobot(ip)
            rc[s] = rb.ResponseCollector()

        with HardwareLeaderSource() as leader:
            leader.wait_first_frame(2.0)

            for side in IPS:
                other = "right" if side == "left" else "left"

                current, _ = read_pair(channels)

                for s in IPS:
                    if max(abs(current[s] - EXPECTED[s])) > 0.1:
                        raise RuntimeError(
                            f"{s}: unexpected start pose"
                        )

                _, _, _, pressed = leader_state(leader)

                if any(pressed.values()):
                    raise RuntimeError("Release both clutches")

                # Actual physical leader determines the movement.
                dq = capture(leader, side, other, current)

                validate(current, side, dq)

                for s in IPS:
                    ret, state = robots[s].get_robot_state(
                        rc[s], timeout=0.5
                    )

                    if (
                        ret.type() != rb.ReturnType.Success
                        or state != rb.RobotState.Idle
                    ):
                        raise RuntimeError(f"{s}: not idle")

                q0, _ = read_pair(channels)

                for s in IPS:
                    if max(abs(q0[s] - current[s])) > 0.05:
                        raise RuntimeError(
                            f"{s}: pose changed during capture"
                        )

                validate(q0, side, dq)

                _, _, _, pressed = leader_state(leader)

                if not pressed[side] or pressed[other]:
                    raise RuntimeError("Clutch changed before send")

                # Send raw controller coordinates, not wrapped angles.
                target = q0[side] + dq
                scale, _ = watch.speed_scale(target, robot)

                print(
                    f"{side.upper()} REAL MOVE: "
                    f"{dq.round(3)} deg",
                    flush=True,
                )

                # Exact move_j API verified on RBPodo 0.16.14.
                ret = robots[side].move_j(
                    rc[side],
                    target,
                    2.0 * scale,
                    5.0 * scale,
                    timeout=0.5,
                    return_on_err=True,
                )

                if ret.type() != rb.ReturnType.Success:
                    raise RuntimeError(
                        f"{side}: move rejected: {ret}"
                    )

                deadline = time.monotonic() + 8

                while time.monotonic() < deadline:
                    actual, states = read_pair(
                        channels, active=side
                    )

                    _, _, _, pressed = leader_state(leader)

                    if not pressed[side] or pressed[other]:
                        raise RuntimeError(
                            "Clutch changed during motion"
                        )

                    if max(abs(
                        actual[other] - q0[other]
                    )) > 0.1:
                        raise RuntimeError(
                            "Inactive follower moved"
                        )

                    lo = np.minimum(q0[side], target) - 0.1
                    hi = np.maximum(q0[side], target) + 0.1

                    if (
                        np.any(actual[side] < lo)
                        or np.any(actual[side] > hi)
                    ):
                        raise RuntimeError(
                            "Motion outside bounded envelope"
                        )

                    validate(actual, side, np.zeros(6))

                    displacement = actual[side] - q0[side]

                    if (
                        states[side] == 1
                        and max(abs(actual[side] - target)) <= 0.05
                        and max(abs(displacement)) >= 0.5 * max(abs(dq))
                    ):
                        print(
                            f"{side.upper()} LEADER MOVE VERIFIED:",
                            displacement.round(3),
                            "deg",
                            flush=True,
                        )

                        EXPECTED[side] = actual[side].copy()
                        break

                    time.sleep(0.02)

                else:
                    raise RuntimeError(
                        "Motion completion timeout"
                    )

                print("Release both clutches.", flush=True)
                deadline = time.monotonic() + 10

                while time.monotonic() < deadline:
                    _, _, _, pressed = leader_state(leader)

                    if not any(pressed.values()):
                        break

                    time.sleep(0.02)

                else:
                    raise RuntimeError("Clutches not released")

        print("\nBOTH PHYSICAL LEADER MOVES VERIFIED")

    except BaseException:
        for s in robots:
            try:
                result = robots[s].task_stop(
                    rc[s],
                    timeout=0.5,
                    return_on_error=True,
                )

                if result.type() != rb.ReturnType.Success:
                    print(f"{s}: stop request not acknowledged")

            except Exception as e:
                print(f"{s}: stop request failed: {e}")

        print("Session stopped. Inspect both controllers.")
        raise

    finally:
        sim.close()


if __name__ == "__main__":
    main()
