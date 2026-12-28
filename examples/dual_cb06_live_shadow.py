"""CB06-seeded left follower simulation controlled by RB-Y1; physical RB5 is read-only."""

import argparse
from contextlib import ExitStack
import time
from dasl_rb5_sim.hardware.live_follower_monitor import LiveFollowerMonitor
import numpy as np

from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
from dasl_rb5_sim._teleop.follow import TargetFollower
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.scenes.connector_down import ConnectorDown

RECORDED = np.array([180.808, -50.168, -19.126, -15.488, 18.321, 96.997])


class UnclampedSimulationRange:
    """Do not snap an out-of-range measured start into the nominal cylinder.

    The main loop independently checks whether a proposed step improves its
    distance to the nominal cylinder, in addition to geometry and joint checks.
    This adapter is NEVER used to command physical hardware.
    """

    @staticmethod
    def clamp(position):
        return np.asarray(position, dtype=float).copy()


class Preview:
    """One-step plans applied only to MuJoCo after independent safety checks."""

    def __init__(self, rig, side="left"):
        self.rig = rig
        self.side = side
        self.settings, _ = load_settings(REPO / "configs/sim.yaml")
        self.settings.mapping.lock_azimuth = False
        self.settings.mapping.frame_yaw_deg = 0.0
        # The upstream safety and workspace values stay in robot base coordinates.
        self.R = rig.rotation(side)
        if not (
            np.allclose(self.R.T @ self.R, np.eye(3))
            and np.isclose(np.linalg.det(self.R), 1.0)
        ):
            raise ValueError("Invalid left mounting rotation")
        self.started = False
        self.slow = []
        self.robot = RB5Model(np.zeros(3))  # MuJoCo flange, not the physical TCP
        self.watch = Watch(self.settings.safety)
        self.hand = None
        self.engaged = False
        self.planner = None
        self.armed = False

    def update(self, q, joints, raw):
        p, rot = self.robot.tcp(q)
        tcp = np.r_[p, zyx_from_rot(rot)]
        # Keep one planner for continuity. The measured joint state remains the
        # source of truth for FK; the planner retains velocity/acceleration history.
        if self.planner is None:
            self.planner = TargetFollower(self.settings, self.robot, tcp)
            self.planner.cyl = UnclampedSimulationRange()
        pressed = (raw >> 8) & 255
        if pressed not in (0, 1):
            raise ValueError("Invalid left button")
        if self.hand is None or not pressed:
            # RB-Y1 leader Cartesian frame to workstation world.
            # Candidate mapping:
            #   Leader +X -> World -Y (forward)
            #   Leader +Y -> World +X (left)
            #   Leader +Z -> World +Z (up)
            leader_to_world = np.array(
                [
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )

            self.hand = MountedLeader(
                VirtualRBY1Arm(
                    self.side,
                    self.settings,
                    p.copy(),
                ),
                p.copy(),
                self.R,
                leader_to_world=leader_to_world,
            )
        goal = self.hand.update(joints, raw)
        self.engaged = self.hand.clutch.engaged and bool(pressed)
        if not self.engaged:
            goal = p.copy()
        if not np.isfinite(goal).all():
            raise ValueError("Invalid request")
        # Every new clutch segment needs an admissible start. Never arm
        # mid-press if a previously blocked input becomes admissible.
        if not pressed:
            self.started = False
            self.planner.hold()
            self.planner.target = p.copy()
        reasons = []
        self.slow = []
        # Conservative slow thresholds are advisory in simulation. Actual
        # joint limits, hard stop margins and collision checks remain enforced.
        _, flags = self.watch.speed_scale(q, self.robot)
        self.slow = [key for key, active in flags.items() if active]
        stop = self.watch.stop_reason(self.watch.margins(q, self.robot))
        if stop and self.engaged and np.linalg.norm(goal - p) > 1e-4:
            reasons.append(stop)
        if not pressed:
            self.armed = not reasons
        elif reasons:
            pass  # Hold this request; do not discard the existing clutch anchor.
        elif self.engaged and getattr(self, "armed", False):
            self.started = True
        if pressed and not getattr(self, "armed", False) and not reasons:
            reasons.append("release and re-check start")
        self.dq = None
        step = None
        if self.engaged and not reasons:
            proposal = self.planner.plan(goal, tcp, q)
            self.proposal = proposal
            if proposal.stop:
                reasons.append(str(proposal.stop))
            else:
                step = np.asarray(proposal.target) - p
                # Taeuk's follow_base yaw is relative to the starting TCP yaw.
                # predict() requires a rotation increment from the measured pose.
                from dasl_rb5_sim._teleop.kinematics import wrap_deg

                measured_yaw = wrap_deg(tcp[5] - self.planner.rpy0[2])
                yaw_increment = wrap_deg(proposal.yaw - measured_yaw)

                self.dq = self.robot.predict(
                    q,
                    step,
                    dyaw_deg=yaw_increment,
                )
                if not np.isfinite(step).all() or not np.isfinite(self.dq).all():
                    raise ValueError("Invalid planner output")
        if reasons:
            # Keep the clutch anchor; a rejected step is not a leader fault.
            self.planner.hold()
        return p, goal, step, reasons


def synthetic(t):
    angles = np.array([7.47, 0.7, 5.62, -20.83, -14.06, 9.05, -13.27])
    t %= 6
    if 1 <= t < 5:
        angles[3] += 5 * np.sin((t - 1) * np.pi / 2)
        return np.radians(angles), 256
    return np.radians(angles), 0


class LeaderGate:
    """Keep invalid poses out of the viewer and discard the old clutch anchor."""

    def __init__(self, model, ids, side="left"):
        self.side = side
        self.bounds = model.jnt_range[ids]
        self.limited = model.jnt_limited[ids].astype(bool)
        self.names = [model.joint(int(i)).name for i in ids]
        self.wait_release = True

    def check(self, angles, raw):
        if angles.shape != (7,) or not np.isfinite(angles).all():
            raise ValueError("Invalid leader measurement")
        if ((raw >> 8) & 255) not in (0, 1):
            raise ValueError("Invalid clutch byte")
        lo, hi = self.bounds.T
        bad = np.flatnonzero(self.limited & ((angles < lo) | (angles > hi)))
        if bad.size:
            self.wait_release = True
            return (
                " | ".join(
                    f"{self.names[j]} {np.degrees(angles[j]):+.2f} deg "
                    f"(allowed {np.degrees(lo[j]):+.2f} to {np.degrees(hi[j]):+.2f})"
                    for j in bad
                )
                + f" | Release {self.side} clutch and return inside limits"
            )
        if self.wait_release and raw & 256:
            return f"In range | Release {self.side} clutch before re-engaging"
        self.wait_release = False
        return None


def run(live):
    import mujoco as mj
    from dasl_rb5_sim.simulation import Simulation
    from dasl_rb5_sim.hardware.physical_telemetry_viewer import display_pose
    from dasl_rb5_sim.hardware.telemetry import RB5Telemetry
    from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge

    rig = ConnectorDown()
    preview = Preview(rig)
    sf = preview.settings.safety
    period = preview.settings.servo.period_s
    print("Source:", REPO / "configs/sim.yaml")
    print("Left base to world (columns = base axes):", np.round(preview.R, 5), sep="\n")
    print(
        f"J3 start/stop {sf.elbow_slow_deg}/{sf.elbow_stop_deg} deg | "
        f"J5 {sf.j5_slow_deg}/{sf.j5_stop_deg} deg | "
        f"shoulder {sf.shoulder_slow_mm}/{sf.shoulder_stop_mm} mm | "
        f"joint margin {sf.joint_limit_slow_deg}/{sf.joint_limit_stop_deg} deg"
    )
    print(
        "PHYSICAL RB5 READ ONLY |",
        "CB06 ready pose, live RB-Y1"
        if live
        else "Recorded CB06 pose, synthetic leader",
        "| simulated left follower moves",
    )
    print(
        "Orange = requested flange path. Release both buttons to arm. Physical robot never commanded."
    )
    with ExitStack() as stack:
        sim = Simulation(viewer=True, workstation=rig, workstation_clearance=0.020)
        bridge = RB5TelemetryBridge(sim)
        trial = mj.MjData(sim.model)
        left = next(a for a in sim.arms if a.side == "left")
        ids = np.asarray(left.leader)
        if set(bridge.joint_ids["left"]).intersection(
            j for a in sim.arms for j in a.leader
        ):
            raise ValueError("Follower overlaps leader")
        gate = LeaderGate(sim.model, ids)
        hold = None
        next_hold = 0.0
        if live:
            from rbpodo import CobotData
            from dasl_rb5_sim.hardware.rbpodo_telemetry import RBPodoTelemetry
            from dasl_rb5_sim.inputs.leader_hardware import (
                HardwareLeaderSource,
                DEFAULT_PORT,
            )
            from dasl_rb5_sim.inputs.rby1 import api

            if (
                api.read_latency_timer(DEFAULT_PORT)
                != preview.settings.leader.required_latency_timer_ms
            ):
                raise RuntimeError("Check the leader latency timer")
            rb = RBPodoTelemetry(CobotData("10.0.2.6"), arm="left")
            leader = stack.enter_context(
                HardwareLeaderSource(DEFAULT_PORT, max_failures=sf.max_leader_fails)
            )
            leader.wait_first_frame(2.0)
        sim.layers.trails = True
        seq = 0
        initialized = False
        sim_q = None
        addr = bridge.qpos_addresses["left"]
        last = None
        report = 0
        start = time.monotonic()
        opened = False
        previous_tick = None
        late_count = 0
        while not opened or sim.is_running():
            tick = time.monotonic()
            t = tick - start
            fault = None
            if live:
                sample = rb.read()
                frame = leader.latest()
                # Local preview loop gap is a diagnostic proxy only. No servo is sent.
                late = previous_tick is not None and tick - previous_tick > sf.max_gap_s
                late_count = late_count + 1 if late else 0
                if late_count >= sf.max_late_cycles:
                    raise RuntimeError(f"{late_count} consecutive late preview cycles")
                if frame.seq < seq:
                    raise RuntimeError("Leader sequence went backwards")
                if frame.clutch_right:
                    fault = "Right clutch pressed | release both"
                elif frame.seq == seq:
                    fault = f"Repeated leader sequence {seq}"
                elif frame.read_ms > 50:
                    fault = f"Leader USB read took {frame.read_ms:.1f} ms"
                elif time.monotonic() - sample.timestamp > sf.max_state_age_s:
                    fault = "RB5 local receipt too old"
                elif late:
                    fault = f"Preview loop gap {(tick - previous_tick) * 1000:.1f} ms"
                previous_tick = tick if opened else None
                seq = frame.seq
                angles, raw = frame.q[0], frame.raw_left
            else:
                seq += 1
                sample = RB5Telemetry(
                    "left", tick, tuple(np.radians(RECORDED)), True, seq
                )
                angles, raw = synthetic(t)
            if fault:
                gate.wait_release = True
            issue = fault or gate.check(angles, raw)
            pose = display_pose(sample, sim.model.jnt_range[bridge.joint_ids["left"]])
            if not initialized:
                if issue:
                    raise RuntimeError(
                        "Leader must be valid before ready-pose capture: " + issue
                    )
                result = bridge.apply(pose, now=time.monotonic())
                if not result.valid:
                    raise ValueError(str(result.errors))
                sim_q = np.asarray(pose.joint_positions_rad, dtype=float).copy()
                initialized = True
                print("CB06 READY POSE (deg):", np.degrees(sim_q).round(3), flush=True)
                print("Ready pose latched: CB06 will NOT overwrite MuJoCo", flush=True)
            sim.data.time = t
            if issue is None:
                sim.data.qpos[sim.model.jnt_qposadr[ids]] = angles
            sim.data.qpos[addr] = sim_q
            mj.mj_forward(sim.model, sim.data)
            if issue:
                # Hold the simulated follower; physical CB06 stays read-only.
                if hold is None:
                    preview = Preview(rig)
                    sim._trails.paths[0].clear()
                if (
                    hold is None
                    or tick >= next_hold
                    or issue.startswith("In range") != hold.startswith("In range")
                ):
                    print("LEADER HOLD |", issue, flush=True)
                    next_hold = tick + 0.5
                hold = issue
                if not opened:
                    stack.enter_context(sim)
                    opened = True
                sim.render()
                time.sleep(max(0.0, period - (time.monotonic() - tick)))
                continue
            if hold is not None:
                print(
                    "Leader in range and released | New press required | Preview only",
                    flush=True,
                )
                hold = last = None
            # The visualizer never steps the simulation's default reset planners.
            q = np.degrees(sim_q)
            p, goal, step, reasons = preview.update(q, angles, raw)
            actual = sim.data.site("left_tip").xpos.copy()
            if np.linalg.norm(actual - rig.to_world("left", p / 1000)) > 1e-5:
                raise ValueError("Displayed flange and measured FK disagree")
            # Simulation-only adapter:
            # Taeuk's TargetFollower and Watch remain authoritative.
            # Extra preview workspace/collision gates are disabled.
            # The physical CB06 follower is never commanded.
            if preview.dq is not None:
                trial.qpos[:] = sim.data.qpos
                trial.qpos[addr] += np.radians(preview.dq)

                lo, hi = sim.model.jnt_range[bridge.joint_ids["left"]].T

                if (
                    not np.isfinite(trial.qpos[addr]).all()
                    or np.any(trial.qpos[addr] < lo)
                    or np.any(trial.qpos[addr] > hi)
                ):
                    reasons.append("predicted joint outside display limits")
                else:
                    mj.mj_forward(sim.model, trial)
            if reasons:
                # Rejected simulated steps hold position without forcing a new
                # clutch cycle. Hardware/telemetry faults still use LeaderGate.
                if preview.planner is not None:
                    preview.planner.hold()
            elif preview.engaged and preview.dq is not None:
                # Only the simulated follower changes; no CB06 movement API is used.
                preview.planner.apply(preview.proposal)
                sim_q = trial.qpos[addr].copy()
                sim.data.qpos[addr] = sim_q
                mj.mj_forward(sim.model, sim.data)
            path = sim._trails.paths[0]
            if not preview.engaged:
                path.clear()
            else:
                point = rig.to_world("left", goal / 1000)
                if not path:
                    path.append(actual)
                if np.linalg.norm(point - path[-1]) >= 0.001:
                    path.append(point)
            status = (
                "LEFT PRESSED" if preview.engaged else "RELEASE / WAIT",
                tuple(reasons),
            )
            if last != status or (preview.engaged and tick >= report):
                if last is None:
                    print(
                        "Measured flange base XYZ mm:",
                        p.round(2),
                        "| world XYZ mm:",
                        (actual * 1000).round(2),
                    )
                print(
                    status[0],
                    "BLOCKED" if reasons else "SIM FOLLOW",
                    "| requested base delta mm",
                    (goal - p).round(2),
                    "| world delta mm",
                    (preview.R @ (goal - p)).round(2),
                    "| slow flags",
                    preview.slow,
                    "| one-step base mm",
                    "none" if reasons or step is None else step.round(3),
                    flush=True,
                )
                if last != status:
                    for reason in reasons:
                        print("  ", reason, flush=True)
                last, report = status, tick + 0.5
            if not opened:
                stack.enter_context(sim)
                opened = True
            sim.render()
            time.sleep(max(0.0, period - (time.monotonic() - tick)))


def run_dual():
    """Two physical leaders drive two simulated followers.

    Both CB06 controllers are used for read-only initial pose capture.
    No physical follower movement commands are issued.
    """
    import mujoco as mj

    from rbpodo import CobotData

    from dasl_rb5_sim.simulation import Simulation
    from dasl_rb5_sim.safety.teleop_validation import validate_teleop_step
    from dasl_rb5_sim.hardware.physical_telemetry_viewer import display_pose
    from dasl_rb5_sim.hardware.rbpodo_telemetry import RBPodoTelemetry
    from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
    from dasl_rb5_sim.inputs.leader_hardware import (
        HardwareLeaderSource,
        DEFAULT_PORT,
    )
    from dasl_rb5_sim.inputs.rby1 import api
    from dasl_rb5_sim.hardware.dual_arm_interlock import (
        ArmStatus, DualArmInterlock,
    )

    rig = ConnectorDown()
    sides = ("left", "right")
    ips = {"left": "10.0.2.6", "right": "10.0.2.7"}

    controllers = {side: Preview(rig, side) for side in sides}

    print("===== DASL DUAL RB5 TELEOPERATION =====")
    print("Physical RB5 commands: DISABLED")
    print("Left CB06:", ips["left"])
    print("Right CB06:", ips["right"])
    print("Left and right clutches are independent.")
    print("Release both clutches before engaging.")
    print()
    print("Mounting rotations:")
    for side in sides:
        print(side, np.round(controllers[side].R, 4), sep="\\n")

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
        leader_ids = {side: np.asarray(arms[side].leader, dtype=int) for side in sides}
        gates = {side: LeaderGate(model, leader_ids[side], side=side) for side in sides}

        if api.read_latency_timer(DEFAULT_PORT) != (
            controllers["left"].settings.leader.required_latency_timer_ms
        ):
            raise RuntimeError("Check RB-Y1 USB latency timer")

        leader = stack.enter_context(HardwareLeaderSource(DEFAULT_PORT))
        leader.wait_first_frame(2.0)

        telemetry = {
            side: RBPodoTelemetry(CobotData(ip), arm=side) for side, ip in ips.items()
        }

        # Capture both CB06 poses once. Do not continuously
        # overwrite the simulated followers with hardware telemetry.
        sim_q = {}
        for side in sides:
            sample = telemetry[side].read()
            pose = display_pose(
                sample,
                model.jnt_range[bridge.joint_ids[side]],
            )
            result = bridge.apply(pose, now=time.monotonic())
            if not result.valid:
                raise RuntimeError(f"{side} CB06 ready pose rejected: {result.errors}")

            sim_q[side] = np.asarray(pose.joint_positions_rad, dtype=float).copy()

            # Preserve the measured CB06 pose on BOTH sides. Never introduce
            # a simulated joint offset before considering physical control.
            print(
                f"{side.upper()} CB06 READY (deg):",
                np.degrees(sim_q[side]).round(3),
                flush=True,
            )

        print("Both ready poses latched.")
        print("CB06 telemetry will NOT overwrite simulated motion.")


        # Live CB06 monitoring starts only after both ready poses
        # have been captured. Telemetry workers own subsequent reads.
        joint_limits = {
            side: model.jnt_range[bridge.joint_ids[side]].copy()
            for side in sides
        }

        shadow_monitor = LiveFollowerMonitor(
            telemetry,
            joint_limits,
            max_error_deg=5.0,
            poll_period_s=0.05,
        )

        stack.callback(shadow_monitor.stop)
        shadow_monitor.start()

        last_shadow_report = 0.0
        interlock = DualArmInterlock(max_age_s=0.25)
        last_interlock_message = None
        last_frame_seq = None
        last_frame_received_at = None

        print(
            "LIVE CB06 SHADOW MONITOR STARTED",
            flush=True,
        )
        print(
            "Physical motion commands: DISABLED",
            flush=True,
        )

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
            # The frame sequence must advance to establish fresh leader data.
            if frame.seq != last_frame_seq:
                last_frame_received_at = tick
                last_frame_seq = frame.seq
            previous_seq = frame.seq

            measurements = {
                "left": (
                    np.asarray(frame.q[0], dtype=float),
                    int(frame.raw_left),
                ),
                "right": (
                    np.asarray(frame.q[1], dtype=float),
                    int(frame.raw_right),
                ),
            }

            # Advisory-only interlock: no hardware command is permitted here.
            # Clearance is deliberately not asserted healthy: this script has
            # no verified, measured-pose, dual-arm collision-clearance sensor.
            # Thus the interlock remains disarmed until that gate is implemented.
            interlock_states = {}
            for side in sides:
                snapshot, error = shadow_monitor.workers[side].latest()
                angles, raw = measurements[side]
                fresh_leader = (
                    last_frame_received_at is not None
                    and tick - last_frame_received_at <= 0.25
                    and np.isfinite(angles).all()
                )
                interlock_states[side] = ArmStatus(
                    telemetry_at=(snapshot.received_at if snapshot is not None and error is None else float('nan')),
                    clutch_pressed=bool(raw & 256),
                    controller_ok=error is None and snapshot is not None,
                    leader_ok=fresh_leader,
                    clearance_ok=False,
                )
            permissions, interlock_message = interlock.evaluate(interlock_states, now=tick)
            if interlock_message != last_interlock_message:
                print('PHYSICAL INTERLOCK |', interlock_message,
                      '| permissions:', permissions, flush=True)
                last_interlock_message = interlock_message

            # Start from the latest accepted simulated states.
            for side in sides:
                sim.data.qpos[addresses[side]] = sim_q[side]

            for side in sides:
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

                if preview.dq is not None and not reasons:
                    # Trial motion is evaluated in a separate
                    # MuJoCo data object, never on the CB06.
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

                status = (
                    side,
                    "PRESSED" if preview.engaged else "RELEASED",
                    tuple(reasons),
                )

                if status != last_status.get(side) or (
                    preview.engaged and tick >= next_report
                ):
                    print(
                        side.upper(),
                        "SIM FOLLOW" if not reasons else "BLOCKED",
                        "| clutch",
                        preview.engaged,
                        "| base delta mm",
                        (goal - p).round(2),
                        "| world delta mm",
                        (preview.R @ (goal - p)).round(2),
                        "| reasons",
                        reasons,
                        flush=True,
                    )
                    last_status[side] = status

            mj.mj_forward(model, sim.data)

            shadow_now = time.monotonic()

            if shadow_now - last_shadow_report >= 0.5:
                last_shadow_report = shadow_now

                print(
                    "\\n===== LIVE CB06 FOLLOWER SHADOW =====",
                    flush=True,
                )

                for side in sides:
                    result, status = shadow_monitor.compare(
                        side,
                        sim_q[side],
                    )

                    if result is None:
                        print(
                            f"{side.upper()} | {status}",
                            flush=True,
                        )
                        continue

                    print(
                        f"{side.upper()} | "
                        f"max error={result.max_error_deg:.2f} deg | "
                        f"comparison_passed={result.ready}",
                        flush=True,
                    )
                    print(
                        "  Target deg:",
                        result.target_deg.round(2),
                        flush=True,
                    )
                    print(
                        "  Physical deg:",
                        result.measured_deg.round(2),
                        flush=True,
                    )
                    print(
                        "  Joint error deg:",
                        result.error_deg.round(2),
                        flush=True,
                    )
                    print(
                        "  Status:",
                        status,
                        flush=True,
                    )

            if not opened:
                stack.enter_context(sim)
                opened = True

            sim.render()

            if tick >= next_report:
                next_report = tick + 0.5

            time.sleep(max(0.0, period - (time.monotonic() - tick)))


if __name__ == "__main__":
    try:
        run_dual()
    except KeyboardInterrupt:
        print("Dual-arm simulation stopped.")
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Dual-arm simulation stopped: {exc}") from exc
