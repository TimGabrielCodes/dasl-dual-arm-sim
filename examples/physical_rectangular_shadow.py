"""Physical integration, LIVE SHADOW ONLY. RB5 transmission is disabled.

The RB-Y1 leaders drive the simulated followers as Experiment 2 does
(rectangular workspace, original simulation profile), except that:

  * the simulated RIGHT follower is pinned to the fresh, read-only CB06 pose
    every cycle (port 5001 telemetry only; the command port is never opened);
  * the physical limits are enforced here, independently of the simulation:
    commissioning speed, acceleration, joint speed and lead, joint travel, and
    a 25 mm Cartesian sphere around the startup TCP, plus the rectangular box;
  * each proposal goes through CommandGate (fail-closed), then ServoSender,
    which is constructed disabled with a backend that refuses every call;
  * a rejected proposal latches the arm until the clutch is released;
  * a telemetry watchdog fails closed on a missing or stale frame and latches
    after repeated failures until the program is restarted;
  * on exit (normal, exception or Ctrl+C) the sender is disabled and the run
    ends with a verified shutdown report;
  * the simulated LEFT follower is locked. Its gate decision is always REJECTED.

The proposals use the verified per-arm TCP offsets (hardware/tcp_config.py), the same
as the physical application.

Live usage:
  .venv/bin/python examples/physical_rectangular_shadow.py \\
      --speed 15 --accel 100 --joint-speed 10 --lead 2 --joint-travel 20

Offline checks only (not for operation):
  --headless --ticks N --test-leader --test-startup --test-telemetry
"""

import argparse
import time
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np

from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
from dasl_rb5_sim.control.dry_run import ACTIVE_ARMS, check_pressed
from dasl_rb5_sim.hardware.cb06_health import assess_cb06, assess_leader_frame
from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel
from dasl_rb5_sim.hardware.tcp_config import (
    TcpConfigError,
    startup_bias,
    verified_offset,
)
from dasl_rb5_sim.hardware.transmit import ServoSender
from dasl_rb5_sim.safety.command_gate import CommandGate, GateInputs
from dasl_rb5_sim.safety.cycle_gate import build_gate_inputs
from dasl_rb5_sim.safety.right_arm_supervisor import (
    RejectionLatch,
    TelemetryWatchdog,
    verified_shutdown,
)
from shared_planner_interactive import (  # Experiment 2 code, reused unchanged
    CB06_IPS,
    SIDES,
    TEST_HOME_DEG,
    Session,
    SyntheticLeader,
    load_sim_settings,
    resolve,
)

# Physical commissioning limits, enforced here independently of the simulation.
PHYSICAL_TRAVEL_MM = 25.0
TRACKING_TOL_DEG = 0.5
WATCHDOG_MAX_FAILURES = 3
ACTIVE_SIDE = "right"
LOCKED_SIDE = "left"


class _NoBackend:
    """Refuses every call. ServoSender is disabled as well: a second guard."""

    def send_servo(self, *args, **kwargs):
        raise RuntimeError("PHYSICAL TRANSMISSION DISABLED: no backend is connected.")


def read_state(side, ip, attempts=3):
    """One validated, read-only CB06 state.

    Returns (deg, sdata, received_monotonic, assessment). Raises if the
    controller cannot be read on the telemetry port.
    """
    channel = CompleteChannel(ip, 5001)
    try:
        for _ in range(attempts):
            packet = channel.request_data(0.2)
            if packet is None:
                continue
            received = time.monotonic()
            sdata = packet.sdata
            assessment = assess_cb06(sdata, active=False)
            q = np.asarray(sdata.jnt_ang, dtype=float).reshape(-1)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise RuntimeError(f"{side} CB06 ({ip}) joint vector invalid")
            return q, sdata, received, assessment
        raise RuntimeError(f"{side} CB06 ({ip}) unavailable: no valid frame")
    finally:
        channel.close()


def simulated_sdata(q_deg):
    """TEST ONLY: a healthy, idle controller state with the given joints.

    Field values follow the documented decoding used by cb06_health.
    """
    q = np.asarray(q_deg, dtype=float).tolist()
    return SimpleNamespace(
        real_vs_simulation_mode=0, init_state_info=6, is_freedrive_mode=0,
        collision_detect_onoff=1, op_stat_collision_occur=0, op_stat_self_collision=0,
        op_stat_sos_flag=0, op_stat_ems_flag=0, op_stat_soft_estop_occur=0,
        default_speed=0.05, robot_state=1, jnt_ang=q, jnt_ref=q,
    )


# Floating-point slack only. The planner clamps exactly to the sphere, so a target at the
# boundary may differ from it by rounding; anything beyond this is a real violation.
PHYSICAL_TRAVEL_SLACK_MM = 1e-6


def physical_travel_reason(target_mm, home_mm, travel_mm=PHYSICAL_TRAVEL_MM):
    distance = float(np.linalg.norm(np.asarray(target_mm, float) - np.asarray(home_mm, float)))
    if distance > travel_mm + PHYSICAL_TRAVEL_SLACK_MM:
        return f"physical Cartesian travel {distance:.2f} mm from startup TCP > {travel_mm:.0f} mm"
    return None


def _residual(session, sdata):
    """Controller TCP minus (model TCP + bias) for the active arm, mm. None if unavailable."""
    if sdata is None or not hasattr(sdata, "tcp_pos"):
        return None
    tcp_pos = np.asarray(sdata.tcp_pos, dtype=float).reshape(-1)
    return float(np.linalg.norm(tcp_pos[:3] - session.tcp(ACTIVE_SIDE)))


def clutch_pressed(raw):
    return ((int(raw) >> 8) & 255) == 1


def locked_decision(session, gate):
    """The locked arm: no proposal is ever made, and the gate must refuse it."""
    inputs = GateInputs(
        side=LOCKED_SIDE,
        target_mm=np.zeros(3),
        dq_deg=np.zeros(6),
        max_dq_deg=session.limits.max_dq_deg,
        telemetry_age_s=0.0,
        max_age_s=1.0,
        tracking_error_deg=0.0,
        tracking_tol_deg=TRACKING_TOL_DEG,
        interlock_allowed=False,
        interlock_reason=f"{LOCKED_SIDE} locked: right-arm-only shadow",
    )
    return gate.evaluate(inputs)


class ShadowController:
    """One control cycle for the right arm. Sends nothing.

    fetch() returns (deg, sdata, received_monotonic, assessment) and may raise.
    leader.latest() returns a leader frame. Both are injected so the cycle can be
    tested with mocked controllers.
    """

    def __init__(self, session, gate, sender, fetch, *, max_age_s, latch=None, watchdog=None):
        self.session = session
        self.last_residual_mm = None  # |controller TCP - (model TCP + bias)| for the active arm
        self.gate = gate
        self.sender = sender
        self.fetch = fetch
        self.max_age_s = float(max_age_s)
        self.latch = latch or RejectionLatch()
        self.watchdog = watchdog or TelemetryWatchdog(self.max_age_s, WATCHDOG_MAX_FAILURES)
        self.locked_q = session.q[LOCKED_SIDE].copy()
        self.sent_targets = []   # targets approved by the gate (none are transmitted)

    def step(self, frame):
        """Run one cycle and return a status line."""
        try:
            deg, sdata, received, assessment = self.fetch()
        except Exception as exc:  # communication failure: fail closed this cycle
            self.watchdog.record_failure(f"{type(exc).__name__}: {exc}")
            return self._fail_closed_line()

        if not self.watchdog.record_ok(time.monotonic() - received):
            return self._fail_closed_line()

        leader_ok, leader_reason = assess_leader_frame(frame)
        if not leader_ok:
            raise RuntimeError(f"leader frame rejected: {leader_reason}")
        # Same refusal as the physical loop: a left clutch press ends the session.
        check_pressed({"left": bool(int(frame.raw_left) & 256),
                       "right": bool(int(frame.raw_right) & 256)}, ACTIVE_ARMS)

        self.session.q[ACTIVE_SIDE] = np.asarray(deg, dtype=float).copy()
        self.session.q[LOCKED_SIDE] = self.locked_q.copy()
        self.last_residual_mm = _residual(self.session, sdata)
        self.measured_tcp = self.session.tcp(ACTIVE_SIDE)  # before the tick moves the state
        self.session.last_proposal.clear()
        status = self.session.tick(frame)
        self.session.q[LOCKED_SIDE] = self.locked_q.copy()  # locked arm never moves

        pressed = clutch_pressed(frame.raw_right)
        self.latch.observe_clutch(pressed)
        if self.latch.latched:
            return f"{ACTIVE_SIDE.upper()} LATCHED until clutch release | " + "; ".join(self.latch.reasons)

        text = status.get(ACTIVE_SIDE, "")
        if not text.startswith("FOLLOW") or ACTIVE_SIDE not in self.session.last_proposal:
            return f"{ACTIVE_SIDE.upper()} NOT PROPOSED | session: {text}"

        proposal = self.session.last_proposal[ACTIVE_SIDE]
        decision, rpy = self._gate(proposal, sdata, received, assessment, leader_reason)
        if decision.accepted:
            self.sender.send(decision.approval, rpy)  # disabled: records intent, sends nothing
            self.sent_targets.append(np.asarray(proposal[0], dtype=float).copy())
            target = np.round(proposal[0], 2)
            offset = float(np.linalg.norm(proposal[0] - self.measured_tcp))
            limits = self.session.limits
            resid = "n/a" if self.last_residual_mm is None else f"{self.last_residual_mm:.3f}"
            return (f"{ACTIVE_SIDE.upper()} PROPOSED (NOT SENT) | target mm {target} | "
                    f"offset {offset:.3f} mm | lead cap (LEAD_MM) {self.session.lead_mm:.3f} | "
                    f"planner max_lead {limits.max_lead_mm:.3f} | planner max_step {limits.max_step_mm:.3f} | "
                    f"FK residual {resid} mm | gate ACCEPTED")
        self.latch.reject(decision.reasons)
        return (f"{ACTIVE_SIDE.upper()} REJECTED, LATCHED until clutch release | "
                + "; ".join(decision.reasons))

    def _fail_closed_line(self):
        if self.watchdog.faulted:
            return (f"{ACTIVE_SIDE.upper()} FAULTED, restart required | "
                    f"{self.watchdog.reason}")
        return (f"{ACTIVE_SIDE.upper()} NO VALID TELEMETRY, fail-closed this cycle "
                f"({self.watchdog.failures}/{self.watchdog.max_failures})")

    def _gate(self, proposal, sdata, received, assessment, leader_reason=None):
        side = ACTIVE_SIDE
        target, dq, _flags = proposal
        faults = assessment.reasons if assessment is not None else ("no telemetry",)
        tracking = assessment.tracking_error_deg if assessment is not None else 0.0
        # Same construction as the physical loop; the envelope verdict comes from the
        # same strict DualEnvelope check that Session ran for this proposal.
        inputs = build_gate_inputs(
            side=side,
            target_mm=target,
            dq_deg=dq,
            max_dq_deg=self.session.limits.max_dq_deg,
            telemetry_age_s=time.monotonic() - received,
            max_age_s=self.max_age_s,
            tracking_error_deg=tracking,
            tracking_tol_deg=TRACKING_TOL_DEG,
            controller_faults=faults,
            interlock_allowed=True,  # see docs/physical_vs_shadow_differences.md, item 4
            interlock_reason=None,
            envelope_info=self.session.last_envelope[side],
            leader_reason=leader_reason,
        )
        decision = self.gate.evaluate(inputs)
        rpy = zyx_from_rot(self.session.models[side].tcp(self.session.q[side])[1])
        return decision, rpy


class RightOnlyLeader:
    """Test leader wrapper: the synthetic leader presses both arms, the shadow runs right only."""

    def __init__(self, inner):
        self.inner = inner

    def latest(self):
        frame = self.inner.latest()
        return SimpleNamespace(q=frame.q, raw_left=0, raw_right=frame.raw_right, seq=frame.seq)


def build_parser():
    ap = argparse.ArgumentParser(description="Physical integration, live shadow (no transmission).")
    ap.add_argument("--speed", type=float, required=True, help="commissioning speed, mm/s")
    ap.add_argument("--accel", type=float, required=True, help="commissioning acceleration, mm/s^2")
    ap.add_argument("--joint-speed", type=float, required=True, help="commissioning joint speed, deg/s")
    ap.add_argument("--lead", type=float, required=True, help="commissioning Cartesian lead, mm")
    ap.add_argument("--joint-travel", type=float, required=True, help="approved joint travel, deg")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--test-leader", action="store_true", help="TEST ONLY: synthetic leader")
    ap.add_argument("--test-startup", action="store_true", help="TEST ONLY: synthetic startup")
    ap.add_argument("--test-telemetry", action="store_true",
                    help="TEST ONLY: telemetry returns the simulated pose, no CB06 contact")
    return ap


def run(args):
    from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
    from dasl_rb5_sim.simulation import Simulation

    choice = resolve("rectangular", profile="commissioning")
    profile = {"speed": args.speed, "accel": args.accel,
               "joint_speed": args.joint_speed, "lead": args.lead}
    max_age_s = float(load_sim_settings().safety.max_state_age_s)
    rig = DASLWorkstation()

    print("===== PHYSICAL INTEGRATION: LIVE SHADOW =====")
    print("RB5 transmission: DISABLED (ServoSender enabled=False; backend refuses all calls).")
    print(f"Active follower: {ACTIVE_SIDE} ({CB06_IPS[ACTIVE_SIDE]}). {LOCKED_SIDE} is locked.")
    print("Physical limits: commissioning speed/accel/joint speed/lead, joint travel, "
          f"{PHYSICAL_TRAVEL_MM:.0f} mm Cartesian sphere, rectangular box.")
    print(f"Telemetry: host read age must be <= {max_age_s} s; "
          f"{WATCHDOG_MAX_FAILURES} consecutive failures latch a fault. The controller clock is not used.")

    startup = {}
    for side in SIDES:
        if args.test_startup:
            startup[side] = (np.asarray(TEST_HOME_DEG, float), None, time.monotonic(), None)
        else:
            startup[side] = read_state(side, CB06_IPS[side])
        deg, _sdata, _rx, assessment = startup[side]
        if assessment is not None and not (assessment.state_ok and assessment.real_mode):
            raise RuntimeError(f"{side} CB06 not ready at startup: {assessment.reasons}")
        print(f"{side.upper()} startup CB06 deg: {np.round(deg, 3)}", flush=True)
    startup_deg = {s: startup[s][0] for s in SIDES}

    sender = ServoSender(backend=_NoBackend(), enabled=False)
    gate = CommandGate()
    sim = Simulation(viewer=not args.headless, workstation=rig, workstation_clearance=0.020)
    tcp_offsets = {s: verified_offset(s) for s in SIDES}
    biases = {}
    for side in SIDES:
        deg, sdata, _rx, _a = startup[side]
        if sdata is None:
            biases[side] = np.zeros(3)  # TEST ONLY path: no controller TCP to compare
            continue
        model = RB5Model(tcp_offsets[side])
        p, R = model.tcp(deg)
        tcp_pos = np.asarray(sdata.tcp_pos, dtype=float).reshape(-1)
        biases[side] = startup_bias(side, p, R, tcp_pos[:3], tcp_pos[3:6])
        print(f"{side.upper()} verified TCP offset mm {tcp_offsets[side]} | "
              f"startup FK bias mm {np.round(biases[side], 3)}", flush=True)
    session = Session(choice, sim, rig, startup_deg, profile, 25.0, args.joint_travel,
                      tcp_offsets=tcp_offsets, biases=biases,
                      planner_sphere_mm=PHYSICAL_TRAVEL_MM, strict_envelope=True)
    print(f"{LOCKED_SIDE.upper()} LOCKED | gate: " + "; ".join(locked_decision(session, gate).reasons),
          flush=True)

    if args.test_telemetry:
        print("TEST ONLY: telemetry is the simulated pose (no CB06 contact).")

        def fetch():
            q = session.q[ACTIVE_SIDE].copy()
            sdata = simulated_sdata(q)
            return q, sdata, time.monotonic(), assess_cb06(sdata, active=False)
    else:
        def fetch():
            return read_state(ACTIVE_SIDE, CB06_IPS[ACTIVE_SIDE])

    controller = ShadowController(session, gate, sender, fetch, max_age_s=max_age_s)
    report = None
    try:
        with ExitStack() as stack:
            if args.test_leader:
                leader = RightOnlyLeader(SyntheticLeader(session.settings.servo.period_s))
                print("TEST ONLY: synthetic leader.")
            else:
                from dasl_rb5_sim.inputs.leader_hardware import DEFAULT_PORT, HardwareLeaderSource
                from dasl_rb5_sim.inputs.rby1 import api

                if api.read_latency_timer(DEFAULT_PORT) != session.settings.leader.required_latency_timer_ms:
                    raise RuntimeError("Check RB-Y1 USB latency timer")
                leader = stack.enter_context(HardwareLeaderSource(DEFAULT_PORT))
                leader.wait_first_frame(2.0)

            period = session.settings.servo.period_s
            if not args.headless:
                stack.enter_context(sim)
            tick = 0
            last_line = None
            next_report = 0.0
            while (tick < args.ticks) if args.headless else sim.is_running():
                start = time.monotonic()
                line = controller.step(leader.latest())
                if line != last_line or (start >= next_report and "PROPOSED" in line):
                    print(line, flush=True)
                    last_line = line
                if start >= next_report:
                    next_report = start + 0.5
                if not args.headless:
                    sim.render()
                tick += 1
                if controller.watchdog.faulted:
                    print("Watchdog fault latched. Stopping; restart is required.", flush=True)
                    break
                time.sleep(max(0.0, period - (time.monotonic() - start)))
            print(f"Finished after {tick} cycles.", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C received. Shutting down.", flush=True)
    finally:
        report = verified_shutdown(sender, channels=())
        print(f"Shutdown: sender disabled={report.sender_disabled} | "
              f"transmitted={report.transmitted_count} | ok={report.ok}", flush=True)
        if report.close_errors:
            print("Shutdown close errors: " + "; ".join(report.close_errors), flush=True)
        print("No RB5 commands were sent.", flush=True)
    return report


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
