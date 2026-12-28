"""Simulation harness for the dual-arm teleoperation decision path.

Reuses the existing DASL dual-arm MuJoCo workstation (Simulation +
DASLWorkstation), the leader input modules (VirtualRBY1Arm, MountedLeader,
LeaderGate), Taeuk's plan_step, and the shared modules used by the physical
script: apply_operating_profile, plan_candidate, DualEnvelope, CommandGate,
ServoSender, DualArmInterlock.

The only replaced component is the actuator. The physical path sends through
Taeuk's RB5.send_servo (move_servo_l). Here SimActuator takes its place and
moves the simulated followers one step toward the commanded pose using the
same RB5Model Jacobian. This is an emulation of the controller, not the CB06
IK, and it is stated as such in the validation report.

Nothing in this module touches hardware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np

from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
from dasl_rb5_sim._teleop.leader import LeaderFilter
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.control.dual_cycle import apply_operating_profile, plan_candidate
from dasl_rb5_sim.hardware.dual_arm_interlock import ArmStatus, DualArmInterlock
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.hardware.transmit import ServoSender
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm, update_leader_filter, wrist_model
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.safety.command_gate import CommandGate, GateInputs
from dasl_rb5_sim.safety.dual_envelope import ApprovedRange, DualEnvelope, LeaderGate
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.simulation import Simulation

SIDES = ("left", "right")

# Leader frame to world; identical to L in examples/dual_cb06_leader_motion.py.
LEADER_TO_WORLD = np.array([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
])

SERVO_DT = 0.02
ENGAGE_TOL_MM = 0.3

# The simulated followers have no separate TCP offset from their flange.
SIM_TCP_OFFSET_MM = np.zeros(3)


@dataclass(frozen=True)
class SimConfig:
    speed_mm_s: float = 100.0
    accel_mm_s2: float = 1000.0
    joint_speed_deg_s: float = 30.0
    travel_mm: float = 300.0
    joint_travel_deg: float = 120.0
    lead_mm: float = 20.0
    # Actuator emulation: fraction of the commanded joint step reached per cycle.
    tracking_alpha: float = 1.0
    # Gate limit for |measured - commanded reference| (degrees), as read_pair uses for the active arm.
    tracking_tol_deg: float = 0.5
    # "sequential": one active arm per streaming segment (current physical policy).
    # "simultaneous": both clutches may stream at once (not in the physical script).
    policy: str = "sequential"
    # Taeuk's LeaderFilter on each leader, as the physical loops use it. False = unfiltered baseline.
    leader_filter: bool = False
    # Offline ablation only: override the filter's deadband [mm] and time constant [s]. None = upstream values.
    leader_deadband_mm: float | None = None
    leader_tau_s: float | None = None


@dataclass
class CycleRecord:
    t: float
    pressed: dict
    selected: str | None
    accepted: bool
    reasons: tuple
    measured_tcp: np.ndarray | None = None
    requested: np.ndarray | None = None
    achieved: np.ndarray | None = None
    dq: np.ndarray | None = None
    tracking_error_mm: float | None = None
    wall_ms: float = 0.0


class SimActuator:
    """Simulated replacement for Taeuk's RB5 backend (send_servo only)."""

    def __init__(self, harness, side):
        self.harness = harness
        self.side = side
        self.commands = []

    def send_servo(self, xyz, rpy):
        self.commands.append((np.asarray(xyz, dtype=float).copy(), np.asarray(rpy, dtype=float).copy()))
        self.harness._actuate(self.side, np.asarray(xyz, dtype=float))


class DualSimTeleop:
    def __init__(self, cfg: SimConfig = SimConfig()):
        self.cfg = cfg

        settings, _ = load_settings(REPO / "configs/real.yaml", real=True)
        settings.mapping.lock_azimuth = False
        settings.mapping.frame_yaw_deg = 0.0
        self.limits = apply_operating_profile(
            settings,
            speed_mm_s=cfg.speed_mm_s,
            accel_mm_s2=cfg.accel_mm_s2,
            joint_speed_deg_s=cfg.joint_speed_deg_s,
            lead_mm=cfg.lead_mm,
        )
        self.settings = settings
        self.watch = Watch(settings.safety)

        self.rig = DASLWorkstation()
        self.sim = Simulation(workstation=self.rig, workstation_clearance=0.020)
        self.bridge = RB5TelemetryBridge(self.sim)

        self.models = {s: RB5Model(SIM_TCP_OFFSET_MM) for s in SIDES}
        self.biases = {s: np.zeros(3) for s in SIDES}

        self.home_deg = {s: self._measured_deg(s) for s in SIDES}
        self.home_tcp = {s: self.fk(s, self.home_deg[s]) for s in SIDES}
        self.rpy = {
            s: zyx_from_rot(self.models[s].tcp(np.deg2rad(self.home_deg[s]))[1])
            for s in SIDES
        }

        self.envelope = DualEnvelope(
            sim=self.sim,
            bridge=self.bridge,
            models=self.models,
            biases=self.biases,
            watch=self.watch,
            home_deg=self.home_deg,
            home_tcp_mm=self.home_tcp,
            travel_mm=cfg.travel_mm,
            joint_travel_deg=cfg.joint_travel_deg,
        )
        self.workspace = {s: ApprovedRange(self.home_tcp[s], cfg.travel_mm) for s in SIDES}
        self.leader_gates = {
            a.side: LeaderGate(self.sim.model, np.asarray(a.leader, dtype=int), side=a.side)
            for a in self.sim.arms
        }
        # One independent filter per leader, persistent across presses (only when opted in).
        self.leader_filters = {
            s: (LeaderFilter(
                settings.mapping.leader_deadband_mm if cfg.leader_deadband_mm is None else cfg.leader_deadband_mm,
                settings.yaw.leader_deadband_deg,
                settings.mapping.leader_filter_tau_s if cfg.leader_tau_s is None else cfg.leader_tau_s,
                settings.servo.period_s)
                if cfg.leader_filter else None)
            for s in SIDES
        }
        self.wrists = {s: wrist_model(s) for s in SIDES} if cfg.leader_filter else {}

        self.actuators = {s: SimActuator(self, s) for s in SIDES}
        self.senders = {s: ServoSender(self.actuators[s], enabled=True) for s in SIDES}
        self.gate = CommandGate()
        self.interlock = DualArmInterlock(max_age_s=settings.safety.max_state_age_s)

        self.t = 0.0
        self.hands = {}
        self.goals = {}
        self.active = set()
        self.previous_target = {}
        self.previous_step = {}
        self.last_send = None
        self.last_raw = {s: 0 for s in SIDES}
        # Commanded joint reference from the last accepted send (like jnt_ref on the controller).
        self.reference_deg = {s: None for s in SIDES}
        self.controller_faults = {s: () for s in SIDES}
        self.records: list[CycleRecord] = []
        self._leader_msgs = ()
        self.max_gap_s = settings.safety.max_gap_s
        self.max_state_age_s = settings.safety.max_state_age_s

    # ----- measured state and kinematics -------------------------------------------------

    def _measured_deg(self, side):
        addr = self.bridge.qpos_addresses[side]
        return np.rad2deg(self.sim.data.qpos[addr]).copy()

    def fk(self, side, q_deg):
        return self.models[side].tcp(np.asarray(q_deg, dtype=float))[0] + self.biases[side]

    def measured_state(self):
        return {s: self._measured_deg(s) for s in SIDES}

    def _actuate(self, side, target_mm):
        """Emulated controller response to one commanded pose (not the CB06 IK)."""
        q = self._measured_deg(side)
        dq = self.models[side].predict(q, target_mm - self.fk(side, q), dyaw_deg=0.0)
        self.reference_deg[side] = q + dq
        q_next = q + self.cfg.tracking_alpha * dq
        addr = self.bridge.qpos_addresses[side]
        self.sim.data.qpos[addr] = np.deg2rad(q_next)
        mj.mj_forward(self.sim.model, self.sim.data)

    # ----- interlock ---------------------------------------------------------------------

    def _statuses(self, raw, *, telemetry_at, clearance_ok, leader_ok):
        return {
            s: ArmStatus(
                telemetry_at=telemetry_at,
                clutch_pressed=bool(int(raw.get(s, 0) or 0) & 256),
                controller_ok=not self.controller_faults[s],
                leader_ok=leader_ok[s],
                clearance_ok=clearance_ok,
            )
            for s in SIDES
        }

    def arm_interlock(self, raw=None):
        """Latched interlock reset. Requires both clutches released and fresh telemetry."""
        raw = self.last_raw if raw is None else raw
        q = self.measured_state()
        clearance_ok = self.envelope.state_clearance(q) is None
        statuses = self._statuses(
            raw, telemetry_at=self.t, clearance_ok=clearance_ok,
            leader_ok={s: True for s in SIDES},
        )
        return self.interlock.reset(statuses, now=self.t)

    # ----- one control cycle -------------------------------------------------------------

    def step(
        self,
        leader_q=None,
        raw=None,
        *,
        telemetry_age_s=0.0,
        controller_faults=None,
        advance=True,
    ) -> CycleRecord:
        """One cycle. leader_q: {side: 7 angles rad or None}; raw: {side: int or None}.

        advance=False models a skipped cycle (no command is evaluated).
        """
        wall0 = time.perf_counter()
        rec = self._step(leader_q, raw, telemetry_age_s, controller_faults, advance, wall0)
        if self._leader_msgs and not rec.accepted and not any(r.startswith("leader") for r in rec.reasons):
            rec.reasons = tuple(rec.reasons) + self._leader_msgs
        return rec

    def _step(self, leader_q, raw, telemetry_age_s, controller_faults, advance, wall0):
        if advance:
            self.t += SERVO_DT
        if controller_faults is not None:
            self.controller_faults = {s: tuple(controller_faults.get(s, ())) for s in SIDES}

        if not advance:
            rec = CycleRecord(self.t, {}, None, False, ("skipped cycle",))
            self.records.append(rec)
            return rec

        raw = {} if raw is None else raw
        leader_q = {} if leader_q is None else leader_q
        self._leader_msgs = ()
        q = self.measured_state()
        feedback_t = self.t - telemetry_age_s

        pressed = {}
        leader_reason = {s: None for s in SIDES}
        for s in SIDES:
            r = raw.get(s)
            angles = leader_q.get(s)
            if r is None:
                leader_reason[s] = "leader handle read failed"
                pressed[s] = False
                continue
            r = int(r)
            self.last_raw[s] = r
            pressed[s] = bool(r & 256)
            if angles is None:
                leader_reason[s] = "leader joint read failed"
                continue
            try:
                issue = self.leader_gates[s].check(np.asarray(angles, dtype=float), r)
            except ValueError as exc:
                leader_reason[s] = str(exc)
                continue
            if issue:
                leader_reason[s] = issue
                continue
            if not pressed[s]:
                self.hands.pop(s, None)
                self.goals.pop(s, None)
                if self.leader_filters[s] is not None:
                    update_leader_filter(self.leader_filters[s], self.wrists[s], angles)
                continue
            p = self.fk(s, q[s])
            if s not in self.hands:
                self.hands[s] = MountedLeader(
                    VirtualRBY1Arm(s, self.settings, p.copy(), leader_filter=self.leader_filters[s]),
                    p.copy(),
                    self.rig.rotation(s),
                    leader_to_world=LEADER_TO_WORLD,
                )
                self.hands[s].update(np.asarray(angles, dtype=float), r & ~0xFF00)
            self.goals[s] = self.hands[s].update(np.asarray(angles, dtype=float), r)

        self._leader_msgs = tuple(f"leader {s}: {leader_reason[s]}" for s in SIDES if leader_reason[s])

        # Release: the arm stops streaming. No command is sent for a released clutch.
        released = [x for x in SIDES if x in self.active and not pressed[x]]
        if released:
            for x in released:
                self.active.discard(x)
                self.previous_target.pop(x, None)
                self.previous_step.pop(x, None)
            # As in the physical script: the gap check restarts after a release.
            self.last_send = None
            rec = CycleRecord(self.t, dict(pressed), released[0], False, ("clutch released: hold",))
            rec.wall_ms = (time.perf_counter() - wall0) * 1000
            self.records.append(rec)
            return rec

        if self.cfg.policy == "sequential" and sum(pressed.values()) > 1:
            return self._reject(pressed, None, ("One active arm per streaming segment",), wall0)

        selected = [s for s in SIDES if pressed[s] and s in self.hands and self.hands[s].clutch.engaged]
        if not selected:
            rec = CycleRecord(self.t, dict(pressed), None, False, ())
            rec.wall_ms = (time.perf_counter() - wall0) * 1000
            self.records.append(rec)
            return rec

        if self.cfg.policy == "sequential":
            if self.active:
                selected = [x for x in selected if x in self.active]
            else:
                selected = selected[:1]
        last = None
        for s in selected:
            last = self._cycle_side(s, pressed, q, feedback_t, leader_reason, telemetry_age_s, wall0)
        return last

    def _reject(self, pressed, side, reasons, wall0):
        rec = CycleRecord(self.t, dict(pressed), side, False, tuple(reasons))
        rec.wall_ms = (time.perf_counter() - wall0) * 1000
        self.records.append(rec)
        return rec

    def _cycle_side(self, s, pressed, q, feedback_t, leader_reason, telemetry_age_s, wall0):
        # Re-read the followers: an earlier arm in this cycle may have moved.
        # Writing a stale snapshot back into the simulation would undo its motion.
        q = self.measured_state()
        if s not in self.active:
            measured = self.fk(s, q[s])
            if np.linalg.norm(self.goals[s] - measured) < ENGAGE_TOL_MM:
                rec = CycleRecord(self.t, dict(pressed), s, False, ())
                rec.wall_ms = (time.perf_counter() - wall0) * 1000
                self.records.append(rec)
                return rec
            if self.cfg.policy == "sequential" and self.active:
                return self._reject(pressed, s, ("Active arm changed",), wall0)
            self.active.add(s)
            self.previous_target[s] = measured.copy()
            self.previous_step[s] = np.zeros(3)

        measured = self.fk(s, q[s])
        goal = self.goals[s]
        ref = self.reference_deg[s]
        tracking_error = 0.0 if ref is None else float(np.max(np.abs(q[s] - ref)))

        candidate = plan_candidate(
            self.previous_target[s], goal, measured, q[s], self.models[s],
            self.workspace[s], self.limits, self.watch, self.previous_step[s], self.cfg.lead_mm,
        )
        if candidate.reason:
            return self._reject(pressed, s, (candidate.reason,), wall0)

        info = self.envelope.candidate(q, s, candidate.dq)

        clearance_ok = info["clearance"] is None
        statuses = self._statuses(
            self.last_raw, telemetry_at=feedback_t, clearance_ok=clearance_ok,
            leader_ok={x: leader_reason[x] is None for x in SIDES},
        )
        allowed, interlock_msg = self.interlock.evaluate(statuses, now=self.t)

        send_t = self.t
        decision = self.gate.evaluate(GateInputs(
            side=s,
            target_mm=candidate.target,
            dq_deg=candidate.dq,
            max_dq_deg=self.limits.max_dq_deg,
            telemetry_age_s=telemetry_age_s,
            max_age_s=self.max_state_age_s,
            tracking_error_deg=tracking_error,
            tracking_tol_deg=self.cfg.tracking_tol_deg,
            interlock_allowed=allowed[s],
            interlock_reason=interlock_msg,
            measured_stop=info["measured_stop"],
            predicted_stop=info["predicted_stop"],
            envelope_reason=info["envelope"],
            clearance_reason=info["clearance"],
            leader_reason=leader_reason[s],
            late_gap_s=None if self.last_send is None else send_t - self.last_send,
            max_gap_s=self.max_gap_s,
        ))

        rec = CycleRecord(
            self.t, dict(pressed), s, False, decision.reasons,
            measured_tcp=measured.copy(), requested=candidate.target.copy(),
            dq=candidate.dq.copy(),
        )
        if not decision.accepted:
            rec.wall_ms = (time.perf_counter() - wall0) * 1000
            self.records.append(rec)
            return rec

        self.senders[s].send(decision.approval, self.rpy[s])
        self.last_send = send_t
        self.previous_step[s] = candidate.target - self.previous_target[s]
        self.previous_target[s] = candidate.target.copy()

        achieved = self.fk(s, self._measured_deg(s))
        rec.accepted = True
        rec.achieved = achieved
        rec.tracking_error_mm = float(np.linalg.norm(candidate.target - achieved))
        rec.wall_ms = (time.perf_counter() - wall0) * 1000
        self.records.append(rec)
        return rec

    # ----- helpers for scripted scenarios ------------------------------------------------

    def leader_home(self, side):
        """Leader joint angles (rad) at the simulation's starting leader pose."""
        return np.deg2rad(self.sim.home[0 if side == "left" else 1])

    def close(self):
        self.sim.close()
