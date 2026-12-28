"""Physical Cartesian teleoperation using Taeuk's RB5 backend."""

import time
import os
import numpy as np
import mujoco as mj
import rbpodo as rb

from dual_cb06_leader_motion import IPS, L, read_pair as read_pair_sync
import threading


from dasl_rb5_sim._teleop.rb5 import RB5
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx, zyx_from_rot
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim.control.dual_cycle import (
    apply_operating_profile,
    held_target_envelope_reasons,
    held_target_increment,
    plan_candidate,
)
from dasl_rb5_sim.hardware.dual_arm_interlock import ArmStatus, DualArmInterlock
from dasl_rb5_sim.hardware.cb06_health import assess_cb06, assess_leader_frame
from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel
from dasl_rb5_sim.hardware.tcp_config import (
    MAX_FK_ERROR_MM,
    check_reconfirmed_offset,
    read_startup_bias,
    verified_offset,
)
from dasl_rb5_sim.safety.rectangular_workspace import CombinedWorkspace
from dasl_rb5_sim.safety.right_arm_supervisor import (
    RejectionLatch,
    TelemetryWatchdog,
    physical_shutdown,
    verified_shutdown,
)
from dasl_rb5_sim.control.stop_dispatch import ServoStreamState
from dasl_rb5_sim.control.dry_run import (
    check_pressed,
    command_backends,
    select_active_arms,
    transmission_from_env,
    shutdown_plan,
)
from dasl_rb5_sim.hardware.transmit import ServoSender
from dasl_rb5_sim.safety.command_gate import CommandGate
from dasl_rb5_sim.control.late_recovery import (
    HOLD,
    TIMING_OUR_BUDGET,
    LateCycleCounter,
    check_timing_policy,
    recovery_config_from_env,
    timing_policy_from_env,
)
from dasl_rb5_sim.safety.cycle_gate import build_gate_inputs
from dasl_rb5_sim.hardware.diagnostics import Diagnostics
from dasl_rb5_sim.safety.dual_envelope import (
    ApprovedRange,
    DualEnvelope,
    GeometryGate,
    LeaderGate,
)
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.inputs.leader_hardware import HardwareLeaderSource
from dasl_rb5_sim.hardware.joint_coordinates import cb06_to_simulation_radians
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.paths import REPO


SPEED_MM_S = float(os.environ["DASL_SPEED_MM_S"])
ACCEL_MM_S2 = float(os.environ["DASL_ACCEL_MM_S2"])
JOINT_SPEED_DEG_S = float(os.environ["DASL_JOINT_SPEED_DEG_S"])

TRAVEL_MM = float(os.environ["DASL_TRAVEL_MM"])
JOINT_TRAVEL_DEG = float(os.environ["DASL_JOINT_TRAVEL_DEG"])

if not (
    np.isfinite(TRAVEL_MM)
    and np.isfinite(JOINT_TRAVEL_DEG)
    and TRAVEL_MM > 0
    and JOINT_TRAVEL_DEG > 0
):
    raise ValueError("Invalid motion envelope")

print(f"Cartesian motion envelope: {TRAVEL_MM} mm")
print(f"Joint motion envelope: {JOINT_TRAVEL_DEG} deg")
LEAD_MM = float(os.environ["DASL_LEAD_MM"])

# Both controllers supply telemetry. Only an explicitly selected arm can transmit.
ARM_MODE, TRANSMIT_BY_ARM = transmission_from_env(os.environ)
ACTIVE_ARMS = select_active_arms(ARM_MODE)
# Late-cycle recovery (Taeuk's freeze-and-resend). Disabled by default. Enabling it is a separate,
# reviewed decision: it changes what happens after a 30 ms gap, not the gap limit itself.
# Selected from the environment. Defaults are strict: recovery off (DASL_LATE_RECOVERY unset or 0),
# our 20 ms budget (DASL_TIMING_POLICY unset). The alternative policy needs supervised clearance.
LATE_RECOVERY = recovery_config_from_env(os.environ)
TIMING_POLICY = timing_policy_from_env(os.environ)
TRANSMIT_ENABLED = TRANSMIT_BY_ARM[ARM_MODE]
# Verified controller TCP settings (port-5000 query). Used for an arm with no
# command connection, so the model needs no controller query.
CONFIGURED_TCP_MM = {s: verified_offset(s) for s in ("right", "left")}  # verified per arm
TRACKING_TOL_DEG = 0.5



# Tracking limits from dual_cb06_leader_motion.read_pair (unchanged values).
LEGACY_TRACKING_ACTIVE_DEG = 0.5
LEGACY_TRACKING_IDLE_DEG = 0.1
SLOW_PAIRED_READ_S = 0.15


def read_pair_health(channels, active=None):
    """Read both CB06 controllers. Returns (q, states, health).

    Communication failures, timeouts and slow reads raise. State problems are
    returned per arm in health, so callers fail closed with the real reasons.
    """
    q, states, health = {}, {}, {}
    started = time.monotonic()

    for side, channel in channels.items():
        packet = channel.request_data(0.05)

        if packet is None:
            raise RuntimeError(f"{side}: telemetry timeout")

        sdata = packet.sdata
        health[side] = assess_cb06(sdata, active=(side == active))
        q[side] = np.asarray(
            getattr(sdata, "jnt_ang", [np.nan] * 6), dtype=float
        ).reshape(-1).copy()
        states[side] = int(getattr(sdata, "robot_state", -1))

    if time.monotonic() - started > SLOW_PAIRED_READ_S:
        raise RuntimeError("Slow paired telemetry read")

    return q, states, health


def tracking_problems(health, active):
    """Legacy strict tracking check: NaN or over the per-arm limit is a problem."""
    problems = {}
    for side, h in health.items():
        limit = (
            LEGACY_TRACKING_ACTIVE_DEG if side == active
            else LEGACY_TRACKING_IDLE_DEG
        )
        if not h.tracking_error_deg <= limit:
            problems[side] = (
                f"tracking {h.tracking_error_deg:.3f} deg > {limit} deg",
            )
    return problems


def require_state_ok(health):
    bad = {s: h.reasons for s, h in health.items() if not h.state_ok}
    if bad:
        raise RuntimeError(f"CB06 state invalid; stopping: {bad}")


class PairedStateReader:
    """Background telemetry for both physical CB06 controllers."""

    def __init__(self, channels):
        self.channels = channels
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.active = None
        self.generation = 0
        self.sample = None
        self.error = None

        self.thread = threading.Thread(
            target=self.run,
            daemon=True,
        )

    def start(self):
        self.thread.start()

    def run(self):
        while not self.stop_event.is_set():
            started = time.monotonic()

            with self.lock:
                active = self.active
                generation = self.generation

            try:
                q, states, health = read_pair_health(
                    self.channels,
                    active=active,
                )

                received = time.monotonic()

                if received - started > 0.04:
                    raise RuntimeError(
                        "Paired telemetry acquisition exceeded 40 ms"
                    )

                with self.lock:
                    if generation == self.generation:
                        self.error = None
                        self.sample = (
                            q,
                            states,
                            health,
                            received,
                            generation,
                        )

            except Exception as exc:
                # A failed read is reported to the caller and the reader keeps running;
                # the watchdog decides when repeated failures become a latched fault.
                with self.lock:
                    if generation == self.generation:
                        self.error = exc
                        self.sample = None

            self.stop_event.wait(
                max(
                    0.,
                    0.01 - (time.monotonic() - started),
                )
            )

    def deactivate(self):
        """Drop the active arm without waiting for telemetry (used on a failed cycle)."""
        with self.lock:
            self.active = None
            self.generation += 1
            self.sample = None

    def select(self, active):
        """Refresh feedback outside the timed servo loop."""

        with self.lock:
            self.active = active
            self.generation += 1
            self.sample = None

            generation = self.generation

        deadline = time.monotonic() + 1.

        while time.monotonic() < deadline:
            with self.lock:
                if (
                    self.sample is not None
                    and self.sample[4] == generation
                ):
                    return

            time.sleep(0.002)

        raise RuntimeError("No fresh paired telemetry")

    def latest_health(self, active):
        """Cached feedback and per-arm health, without blocking on I/O."""

        with self.lock:
            if self.error is not None:
                raise RuntimeError(
                    f"Telemetry fault: {self.error}"
                )

            if active != self.active or self.sample is None:
                raise RuntimeError(
                    "Paired reader mode or sample invalid"
                )

            q, states, health, received, generation = self.sample

            if (
                generation != self.generation
                or time.monotonic() - received > 0.05
            ):
                raise RuntimeError("Stale paired telemetry")

            return (
                {s: v.copy() for s, v in q.items()},
                states.copy(),
                dict(health),
            )

    def latest(self, active):
        """Strict cached feedback: raises on any state or tracking problem."""
        q, states, health = self.latest_health(active)
        require_state_ok(health)
        problems = tracking_problems(health, active)
        if problems:
            raise RuntimeError(f"controller not ready: {problems}")
        return q, states

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1.)


def clip(v, limit):
    return v * min(
        1., limit / max(np.linalg.norm(v), 1e-12)
    )



class ProductionHardware:
    """The only place real hardware is constructed. Tests pass a mock in its place.

    Every method here is a constructor or a prompt; nothing else touches hardware.
    """

    def make_channel(self, side, ip):
        # Read-only data channel (port 5001). Transmission disabled: validated
        # complete-frame reader. Enabled: unchanged rbpodo channel.
        if not TRANSMIT_ENABLED:
            return CompleteChannel(ip, 5001)
        return rb.CobotData(ip, 5001)

    def startup_channel(self, side):
        # None lets read_startup_bias open and close its own read-only channel.
        return None

    def make_backend(self, ip, servo_settings):
        # Opens the command channel (port 5000) when constructed.
        return RB5(ip, servo_settings)

    def make_leader(self):
        return HardwareLeaderSource()

    def confirm(self, prompt):
        return input(prompt)

    def event(self, kind, **fields):
        """Decision log. Production prints nothing extra; tests record every event."""


def main(hardware=None):
    hw = hardware if hardware is not None else ProductionHardware()
    # Use the configured timing policy unless the offline harness overrides it.
    timing_policy = check_timing_policy(getattr(hw, "timing_policy", None) or TIMING_POLICY)
    print(
        f"Timing policy: {timing_policy} | late-cycle recovery: "
        f"{'ENABLED' if LATE_RECOVERY.enabled else 'disabled'}",
        flush=True,
    )
    settings, _ = load_settings(
        REPO / "configs/real.yaml",
        real=True,
    )

    settings.mapping.lock_azimuth = False
    settings.mapping.frame_yaw_deg = 0.

    period = settings.servo.period_s

    limits = apply_operating_profile(
        settings,
        speed_mm_s=SPEED_MM_S,
        accel_mm_s2=ACCEL_MM_S2,
        joint_speed_deg_s=JOINT_SPEED_DEG_S,
        lead_mm=LEAD_MM,
    )

    print("===== OPERATING PROFILE =====")
    print("Selected follower:", ARM_MODE, "| Transmission:", "LIVE" if TRANSMIT_ENABLED else "DISABLED (dry run)")
    print("Maximum TCP speed:", SPEED_MM_S, "mm/s")
    print("Maximum acceleration:", ACCEL_MM_S2, "mm/s²")
    print("Maximum joint speed:", JOINT_SPEED_DEG_S, "deg/s")
    print("Cartesian envelope:", TRAVEL_MM, "mm")
    print("Joint envelope:", JOINT_TRAVEL_DEG, "deg")
    print("Maximum target lead:", LEAD_MM, "mm")

    rig = DASLWorkstation()

    sim = Simulation(
        workstation=rig,
        workstation_clearance=0.020,
    )

    bridge = RB5TelemetryBridge(sim)
    trial = mj.MjData(sim.model)
    home_tcp = {}

    watch = Watch(settings.safety)

    gates = {
        a.side: LeaderGate(
            sim.model,
            np.asarray(a.leader, dtype=int),
            side=a.side,
        )
        for a in sim.arms
    }

    # Taeuk's RB5 backend opens the command channel (port 5000) when constructed.
    # It is built only when transmission is enabled, and only for the active arm.
    # arms is passed explicitly: only the selected follower may get a backend.
    backends = command_backends(
        TRANSMIT_ENABLED,
        IPS,
        lambda ip: hw.make_backend(ip, settings.servo),
        ACTIVE_ARMS,
    )

    # Read-only data channels (port 5001) for every arm, independent of backends.
    # Transmission disabled: validated complete-frame reader (app-side, no
    # upstream change). Transmission enabled: unchanged rbpodo channel.
    channels = {s: hw.make_channel(s, ip) for s, ip in IPS.items()}

    models = {}
    biases = {}
    rpy = {}

    stream = ServoStreamState()
    reader = None
    senders = {}
    # One rejection latch per active arm: cleared only by a released clutch read.
    latches = {s: RejectionLatch() for s in ACTIVE_ARMS}
    # Consecutive telemetry failures stop proposals; three in a row latch a fault.
    watchdog = TelemetryWatchdog(settings.safety.max_state_age_s, max_failures=3)

    def read_pair(channels, active=None):
        if reader is None:
            return read_pair_sync(channels, active=active)
        return reader.latest(active)

    def read_pair_with_health(channels, active=None):
        if reader is None:
            return read_pair_health(channels, active=active)
        return reader.latest_health(active)

    def fk(s, q):
        return models[s].tcp(q)[0] + biases[s]

    envelope = None  # created once the home poses are known

    def validate(q, side, dq):
        """Raise on any envelope, stop-margin or clearance violation."""
        info = envelope.candidate(q, side, dq)
        reasons = [
            r for r in (
                info["measured_stop"],
                info["predicted_stop"],
                info["envelope"],
                info["clearance"],
            ) if r
        ]
        if reasons:
            raise RuntimeError("; ".join(reasons))

    def stop_active(s):
        """Request a controller stop and verify idle feedback."""

        if s not in ACTIVE_ARMS:
            raise RuntimeError(f"{s} arm is not selected for this run; no stop is sent to it")

        if not TRANSMIT_ENABLED:
            print("DRY RUN: would task_stop", s, flush=True)
            return None

        b = backends[s]

        b.robot.enable_waiting_ack(b.rc)

        result = b.robot.task_stop(
            b.rc,
            timeout=0.5,
            return_on_error=True,
        )

        if result.type() != rb.ReturnType.Success:
            raise RuntimeError("Stop not acknowledged")

        if reader is not None:
            reader.select(s)

        deadline = time.monotonic() + 3.0

        while time.monotonic() < deadline:
            q, states = read_pair(channels, active=s)

            if all(v == 1 for v in states.values()):
                return q

            time.sleep(0.02)

        raise RuntimeError("Both controllers not idle")

    def reject_proposal(s, reasons):
        """Block the arm after a rejected proposal; the latch lasts until clutch release.

        Stops the active stream first, the same stop used for a clutch release.
        Returns None so the caller can reset its last-send time.
        """
        latches[s].reject(reasons)
        hw.event("rejected", side=s, reasons=list(reasons))
        diag.rejected()
        diag.event(
            f"PROPOSAL REJECTED ({s}); blocked until clutch release: "
            + "; ".join(reasons)
        )
        if stream.side is not None:
            stream.release(stop_active)
        reader.select(None)
        hands.clear()
        goals.clear()
        return None

    idle_confirmed = {}

    def stop_and_confirm(s):
        """Shutdown stop for one arm, through the reviewed stop_active path only.

        stop_active raises unless the stop is acknowledged and both controllers
        report idle; a passing call is recorded for physical_shutdown.
        """
        hw.event("stop_request", side=s)
        stop_active(s)
        idle_confirmed[s] = True
        return True

    def idle_was_confirmed(s):
        return idle_confirmed.get(s, False)

    # Operator diagnostics: queued output, 5 Hz status, prompt events, shutdown summary.
    diag = Diagnostics()
    diag_state = {
        "pressed": {"left": False, "right": False},
        "arm": None,
        "measured": None,
        "proposed": None,
        "displacement": None,
        "tracking": None,
        "gate": "n/a",
        "telemetry_age_ms": None,
        "cycle_ms": None,
        "transmit": "ENABLED" if TRANSMIT_ENABLED else "DISABLED (dry run)",
    }

    exit_error = None

    try:
        # Use the current physical positions.
        # No automatic move to Taeuk's tabletop ready pose.
        home, _ = read_pair(channels)

        for s in IPS:
            b = backends.get(s)
            if b is None:
                offset = CONFIGURED_TCP_MM[s]
                models[s] = RB5Model(offset)
                _, R = models[s].tcp(home[s])
                # Startup FK bias from one read-only telemetry frame (not zero).
                biases[s], _q_ref = read_startup_bias(s, IPS[s], channel=hw.startup_channel(s))
                rpy[s] = zyx_from_rot(R)
                print(
                    s.upper(),
                    "\nMeasured joints:", home[s].round(3),
                    "\nTCP offset (configured):", offset.round(3),
                    "\nFK residual (controller - model): "
                    f"{np.round(biases[s], 2).tolist()} mm, "
                    f"|{float(np.linalg.norm(biases[s])):.2f}| mm "
                    f"(limit {MAX_FK_ERROR_MM:.1f} mm, read-only, no command connection)",
                )
                continue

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
            # Verified per-arm TCP (get_tcp_info/get_tfc_info): refuse any other value.
            check_reconfirmed_offset(s, offset, rotation_offset)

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

        home_tcp.update({s: fk(s, home[s]) for s in IPS})

        envelope = DualEnvelope(
            sim=sim,
            bridge=bridge,
            models=models,
            biases=biases,
            watch=watch,
            home_deg=home,
            home_tcp_mm=home_tcp,
            travel_mm=TRAVEL_MM,
            joint_travel_deg=JOINT_TRAVEL_DEG,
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

        if hw.confirm(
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

        reader = PairedStateReader(channels)
        reader.start()
        reader.select(None)

        with hw.make_leader() as leader:
            leader.wait_first_frame(2.)

            senders = {
                s: ServoSender(backends.get(s), enabled=TRANSMIT_ENABLED)
                for s in ACTIVE_ARMS
            }
            gate = CommandGate()
            interlock = DualArmInterlock(
                max_age_s=settings.safety.max_state_age_s,
            )

            frame0 = leader.latest()
            leader_ok0, leader_reason0 = assess_leader_frame(frame0)
            if not leader_ok0:
                raise RuntimeError(
                    f"leader frame rejected: {leader_reason0}"
                )
            q0, _, health0 = read_pair_with_health(channels)
            require_state_ok(health0)
            startup_tracking = tracking_problems(health0, None)
            if startup_tracking:
                raise RuntimeError(
                    f"controller not ready: {startup_tracking}"
                )
            t0 = time.monotonic()
            armed, arm_msg = interlock.reset(
                {
                    x: ArmStatus(
                        telemetry_at=t0,
                        clutch_pressed=bool(
                            int(getattr(frame0, "raw_" + x)) & 256
                        ),
                        controller_ok=health0[x].state_ok,
                        leader_ok=leader_ok0,
                        clearance_ok=envelope.state_clearance(q0) is None,
                    )
                    for x in IPS
                },
                now=t0,
            )
            print("INTERLOCK:", arm_msg, flush=True)
            if not armed:
                raise RuntimeError(arm_msg)

            hands = {}
            goals = {}

            seq = None
            last_send = None
            stream.target = None
            previous_timing = {}
            progress = time.monotonic()
            progress_q = None

            print(
                "\nCARTESIAN TELEOP ACTIVE"
                f"\nHold the {ARM_MODE} clutch only. The other clutch aborts the session."
                "\nRelease clutch to stop."
                "\nCtrl+C to exit.",
                flush=True,
            )

            late_counter = LateCycleCounter(LATE_RECOVERY)
            while True:
                start = time.monotonic()
                timing = {}
                cycle_late = False  # set when this cycle's gap has already been counted as late
                # Rate-limited (5 Hz) status; the line is built only when due and never blocks.
                diag.status(lambda: diag_state, now=start)

                if (
                    last_send is not None
                    and start - last_send
                    > settings.safety.max_gap_s
                ):
                    if late_counter.on_late() == HOLD:
                        cycle_late = True
                        diag.event(
                            f"LATE CYCLE ({late_counter.consecutive} in a row): "
                            f"gap={(start-last_send)*1000:.2f} ms; target will be held"
                        )
                    elif not LATE_RECOVERY.enabled:
                        raise RuntimeError(
                            f"Servo cycle deadline missed: "
                            f"gap={(start-last_send)*1000:.2f} ms; "
                            f"previous={previous_timing}"
                        )
                    else:
                        raise RuntimeError(
                            f"{late_counter.consecutive} consecutive late cycles: "
                            f"gap={(start-last_send)*1000:.2f} ms; "
                            f"previous={previous_timing}"
                        )

                read_started = time.monotonic()
                try:
                    q, _, health = read_pair_with_health(
                        channels,
                        active=stream.side,
                    )
                except RuntimeError as exc:
                    watchdog.record_failure(str(exc))
                    fresh = False
                    failure = str(exc)
                else:
                    fresh = watchdog.record_ok(
                        time.monotonic() - read_started
                    )
                    failure = "stale or failed telemetry"

                if not fresh:
                    hw.event("telemetry_failure", reason=failure)
                    diag.event(f"telemetry failure: {failure}")
                    if watchdog.faulted:
                        diag.event("FAULT: telemetry watchdog latched; run ends")
                        raise RuntimeError(
                            f"Telemetry watchdog latched: {watchdog.reason}"
                        )
                    # No proposal from a failed cycle; a stream in progress is stopped.
                    print(
                        f"TELEMETRY CYCLE FAILED ({failure}); no proposal this cycle",
                        flush=True,
                    )
                    if stream.side is not None:
                        stream.release(stop_active)
                    reader.deactivate()
                    hands.clear()
                    goals.clear()
                    last_send = None
                    time.sleep(period)
                    continue

                require_state_ok(health)

                feedback_t = time.monotonic()
                timing["feedback_ms"] = (
                    time.monotonic() - start
                ) * 1000

                frame = leader.latest()
                leader_ok, leader_reason = assess_leader_frame(frame)
                if not leader_ok:
                    raise RuntimeError(
                        f"leader frame rejected: {leader_reason}"
                    )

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

                check_pressed(pressed, ACTIVE_ARMS)
                diag_state["pressed"] = dict(pressed)

                for s in ACTIVE_ARMS:
                    was_latched = latches[s].latched
                    latches[s].observe_clutch(pressed[s])
                    if was_latched and not latches[s].latched:
                        diag.event(f"{s} latch cleared by clutch release")

                if stream.side is not None:
                    other = (
                        "right"
                        if stream.side == "left"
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
                    stream.side is not None
                    and not pressed[stream.side]
                ):
                    # Target is cleared before the stop request; see ServoStreamState.
                    stream.release(stop_active)
                    reader.select(None)
                    last_send = None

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
                        s for s in ACTIVE_ARMS
                        if pressed[s]
                        and s in hands
                        and hands[s].clutch.engaged
                        and latches[s].allows_proposal()
                    ),
                    None,
                )

                if selected is None:
                    time.sleep(0.005)
                    continue

                s = selected

                measured = fk(s, q[s])
                diag_state["arm"] = s
                diag_state["measured"] = measured
                diag_state["tracking"] = health[s].tracking_error_deg

                if stream.side is None:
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

                    reader.select(s)
                    if TRANSMIT_ENABLED:
                        backends[s].begin_streaming()

                    stream.side = s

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
                    stream.target = measured.copy()
                    previous_step = np.zeros(3)

                    # Commissioning sphere, then the rectangular box (the sphere lies inside it,
                    # so this equals the sphere alone; the box is an independent restriction).
                    workspace = CombinedWorkspace(
                        home_tcp[s], rig.rotation(s), TRAVEL_MM
                    )

                    progress_q = q[s].copy()
                    progress = time.monotonic()

                    print(
                        s.upper(),
                        "CARTESIAN STREAM START",
                        flush=True,
                    )

                else:
                    if s != stream.side:
                        raise RuntimeError(
                            "Active arm changed"
                        )

                    error_start = time.monotonic()
                    if TRANSMIT_ENABLED:
                        backends[s].check_errors()

                    timing["errors_ms"] = (
                        time.monotonic() - error_start
                    ) * 1000

                timing["before_plan_ms"] = (
                    time.monotonic() - start
                ) * 1000

                plan_start = time.monotonic()

                candidate = plan_candidate(
                    stream.target,
                    goals[s],
                    measured,
                    q[s],
                    models[s],
                    workspace,
                    limits,
                    watch,
                    previous_step,
                    LEAD_MM,
                )

                timing["plan_ms"] = (
                    time.monotonic() - plan_start
                ) * 1000

                if candidate.reason:
                    last_send = reject_proposal(s, [candidate.reason])
                    continue

                requested = candidate.target
                dq = candidate.dq
                diag_state["proposed"] = requested
                diag_state["displacement"] = float(np.linalg.norm(requested - home_tcp[s]))

                guard_start = time.monotonic()

                info = envelope.candidate(q, s, dq)

                timing["validation_ms"] = (
                    time.monotonic() - guard_start
                ) * 1000

                timing["preflight_ms"] = (
                    time.monotonic() - start
                ) * 1000

                # Confirm the clutch is still held before transmission.
                latest = leader.latest()
                leader_ok, leader_reason = assess_leader_frame(latest)
                if not leader_ok:
                    raise RuntimeError(
                        f"leader frame rejected: {leader_reason}"
                    )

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
                    and not cycle_late
                ):
                    if late_counter.on_late() != HOLD:
                        if not LATE_RECOVERY.enabled:
                            raise RuntimeError(
                                f"Missed servo deadline before transmission: "
                                f"gap={(now-last_send)*1000:.2f} ms; "
                                f"current={timing}; previous={previous_timing}"
                            )
                        raise RuntimeError(
                            f"{late_counter.consecutive} consecutive late cycles before "
                            f"transmission: gap={(now-last_send)*1000:.2f} ms; "
                            f"current={timing}; previous={previous_timing}"
                        )
                    cycle_late = True
                    diag.event(
                        f"LATE CYCLE ({late_counter.consecutive} in a row) before transmission: "
                        f"gap={(now-last_send)*1000:.2f} ms; target held, re-validated from measured pose"
                    )

                if timing_policy == TIMING_OUR_BUDGET and now - start > period:
                    raise RuntimeError(
                        f"Planning exceeded the 20 ms cycle budget: "
                        f"cycle={(now-start)*1000:.2f} ms; "
                        f"current={timing}; previous={previous_timing}"
                    )

                if cycle_late:
                    # Late hold: the frozen target is re-validated against the measured pose now.
                    # Its increment is taken from the measured TCP, not zero, and the envelope is
                    # evaluated fresh. The planned step's envelope result is discarded.
                    requested = stream.target.copy()
                    tcp_now = fk(s, q[s])
                    dq, hold_reasons = held_target_increment(models[s], q[s], requested, tcp_now)
                    if not hold_reasons:
                        info = envelope.candidate(q, s, dq)
                        hold_reasons = held_target_envelope_reasons(info, requested, workspace)
                    if hold_reasons:
                        last_send = reject_proposal(s, hold_reasons)
                        continue
                    timing["hold_tcp_gap_mm"] = float(np.linalg.norm(requested - tcp_now))

                send_start = time.monotonic()

                # Live state from this cycle: controller health and leader frame.
                status = {
                    x: ArmStatus(
                        telemetry_at=feedback_t,
                        clutch_pressed=bool(
                            int(getattr(latest, "raw_" + x)) & 256
                        ),
                        controller_ok=health[x].state_ok,
                        leader_ok=leader_ok,
                        clearance_ok=info["clearance"] is None,
                    )
                    for x in IPS
                }

                allowed, interlock_msg = interlock.evaluate(
                    status,
                    now=send_start,
                )

                decision = gate.evaluate(
                    build_gate_inputs(
                        side=s,
                        target_mm=requested,
                        dq_deg=dq,
                        max_dq_deg=limits.max_dq_deg,
                        telemetry_age_s=send_start - feedback_t,
                        max_age_s=settings.safety.max_state_age_s,
                        tracking_error_deg=health[s].tracking_error_deg,
                        tracking_tol_deg=TRACKING_TOL_DEG,
                        controller_faults=health[s].reasons,
                        interlock_allowed=allowed[s],
                        interlock_reason=interlock_msg,
                        envelope_info=info,
                        late_gap_s=(
                            None if (last_send is None or cycle_late)
                            else send_start - last_send
                        ),
                        max_gap_s=settings.safety.max_gap_s,
                    )
                )

                diag_state["gate"] = (
                    "ACCEPTED" if decision.accepted
                    else "REJECTED: " + "; ".join(decision.reasons)
                )
                diag_state["telemetry_age_ms"] = (send_start - feedback_t) * 1000

                if not decision.accepted:
                    last_send = reject_proposal(s, list(decision.reasons))
                    continue

                # Taeuk's move_servo_l is reached only through the sender.
                senders[s].send(decision.approval, rpy[s])
                hw.event("approved", side=s, target=requested.tolist(), transmitted=senders[s].records[-1].transmitted)
                diag.approved(transmitted=senders[s].records[-1].transmitted)
                last_send = send_start
                if cycle_late:
                    late_counter.on_hold_sent()
                    hw.event("late_hold", side=s, target=requested.tolist())
                else:
                    late_counter.on_transmitted_on_time()

                timing["send_ms"] = (
                    time.monotonic() - send_start
                ) * 1000

                timing["work_ms"] = (
                    time.monotonic() - start
                ) * 1000

                previous_timing = timing.copy()

                previous_step = requested - stream.target
                stream.target = requested.copy()

                # Encoder progress is judged only against motion that reached the controller.
                # A dry-run approval is not motion, so the follower cannot be expected to move
                # and must not start the no-progress clock. With transmission enabled every
                # approval is transmitted, so this check is unchanged there.
                if senders[s].records[-1].transmitted:
                    if (
                        np.linalg.norm(
                            fk(s, q[s]) - fk(s, progress_q)
                        ) > 0.2
                    ):
                        progress_q = q[s].copy()
                        progress = last_send

                    elif (
                        np.linalg.norm(requested - measured) > 0.25
                        and last_send - progress > 2.
                    ):
                        raise RuntimeError(
                            "No encoder progress during requested motion"
                        )

                diag_state["cycle_ms"] = (time.monotonic() - start) * 1000

                time.sleep(
                    max(
                        0.,
                        start + period - time.monotonic(),
                    )
                )

    except KeyboardInterrupt:
        print("Stopping teleoperation")

    except BaseException as exc:
        exit_error = exc
        raise

    finally:
        # Clean exit (Ctrl+C or normal return) ends servo mode normally when a
        # target exists; any error uses the emergency stop. Taeuk's rule.
        try:
            if TRANSMIT_ENABLED:
                action = stream.shutdown(
                    backends,
                    exit_error,
                    rpy,
                    settings.safety.hold_on_exit_s,
                    settings.servo.period_s,
                )
            else:
                # Dry run: report the stop that would run. Nothing is called.
                action = shutdown_plan(False, stream.side, exit_error, stream.target)
            if action is not None:
                print("Servo stream stop:", action, flush=True)

        except Exception as exc:
                print(
                    "STOP NOT CONFIRMED; use physical stop system:",
                    exc,
                    flush=True,
                )

        # Disable every sender before any stop verification or further exit step.
        for snd in senders.values():
            verified_shutdown(snd, ())

        # Verification needs the telemetry reader still running (stop_active uses it).
        if TRANSMIT_ENABLED and senders:
            report = physical_shutdown(
                ACTIVE_ARMS,
                stop=stop_and_confirm,
                read_idle=idle_was_confirmed,
            )
            for side, entry in report.sides.items():
                hw.event("shutdown", side=side, ok=entry.ok)
                print(
                    f"SHUTDOWN {side}: stop_ack={entry.stop_acknowledged} "
                    f"idle={entry.idle_verified} errors={entry.errors}",
                    flush=True,
                )
            if not report.ok:
                print(
                    "STOP NOT CONFIRMED; use physical stop system",
                    flush=True,
                )
        elif not TRANSMIT_ENABLED:
            print("DRY RUN: no controller stop sent; shutdown verification skipped", flush=True)

        if reader is not None:
            reader.close()

        diag.close()  # drains queued lines, then prints the shutdown summary
        hw.event("exit", error=None if exit_error is None else type(exit_error).__name__)
        sim.close()


if __name__ == "__main__":
    main()
