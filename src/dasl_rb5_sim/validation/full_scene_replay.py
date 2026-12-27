"""Replay recorded leader demonstrations through the full DASL MuJoCo scene.

Offline only. Nothing connects to hardware, nothing transmits.

Two loops over the same recorded leader input and the same start pose:

  sim       The working-simulation planner (Taeuk's TargetFollower with the
            unclamped range that the simulation uses), gated per step by
            validate_teleop_step (joint limits, step size, inter-arm clearance),
            as in examples/compare_workstation_teleop.py.

  physical  The physical planner (plan_candidate with the approved sphere and the
            operating-profile caps), gated per candidate by DualEnvelope.candidate
            (stop margins, approved sphere and joint envelope, MuJoCo clearance),
            as in examples/dual_cb06_cartesian_async.py. Any reason blocks the
            stream until the clutch is released.

Both loops write the follower joints through the same plant: q <- q + dq.
"""

from dataclasses import dataclass, field

import time

import mujoco as mj
import numpy as np

from dasl_rb5_sim._teleop.follow import TargetFollower
from dasl_rb5_sim._teleop.kinematics import RB5Model, wrap_deg, zyx_from_rot
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.control.dual_cycle import apply_operating_profile, plan_candidate
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.safety.dual_envelope import ApprovedRange, DualEnvelope
from dasl_rb5_sim.safety.teleop_validation import validate_teleop_step
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.validation.planner_replay import (
    LEADER_TO_WORLD,
    UnclampedSimulationRange,
    cylinder_violations,
    summarize,
    yaw_span_deg,
)

SIDES = ("left", "right")
Q0_DEG = (0.0, 0.0, 105.0, 0.0, 90.0, 0.0)
# Follower flange-to-TCP offsets used by the physical path (see
# docs/tcp_offset_verification_procedure.md). Right is zero; left is the
# measured flange-frame offset from the earlier verification.
OFFSETS_MM = {"right": (0.0, 0.0, 0.0), "left": (0.0, -187.0, -40.0)}


@dataclass
class Trace:
    t: np.ndarray
    q: np.ndarray       # (N, 7) leader joints, radians, for the active arm
    raw: np.ndarray     # (N,) leader tool register


@dataclass
class Run:
    name: str
    tcp: list = field(default_factory=list)
    goal: list = field(default_factory=list)
    target: list = field(default_factory=list)
    engaged: list = field(default_factory=list)
    stop: list = field(default_factory=list)
    compute_ms: list = field(default_factory=list)
    segments: int = 0
    rearm_cycles: list = field(default_factory=list)


def categorize(reason):
    r = reason.lower()
    if "clearance" in r or "collision" in r:
        return "collision/clearance"
    if "envelope" in r or "approved" in r and "lead" not in r:
        return "approved envelope"
    if "lead" in r:
        return "lead/step limit"
    if "j5" in r or "j3" in r or "predicted" in r or "stop" in r or "singular" in r:
        return "joint/singularity margin"
    if "limit" in r or "display" in r:
        return "joint limit"
    if "blocked" in r:
        return "blocked until release"
    if "range" in r:
        return "range/sphere"
    return "other"


class SceneReplay:
    """One MuJoCo workstation with both followers; reused across runs."""

    def __init__(self, config="configs/real.yaml"):
        self.config = config
        self.rig = DASLWorkstation()
        self.sim = Simulation(viewer=False, workstation=self.rig, workstation_clearance=0.020)
        self.bridge = RB5TelemetryBridge(self.sim)
        self.models = {s: RB5Model(np.asarray(OFFSETS_MM[s], float)) for s in SIDES}
        self.biases = {s: np.zeros(3) for s in SIDES}
        self.addresses = {s: self.bridge.qpos_addresses[s] for s in SIDES}
        self.joint_ids = self.bridge.joint_ids

    def fresh_settings(self):
        s, _ = load_settings(REPO / self.config, real=True)
        return s

    def home_state(self):
        home = {s: np.asarray(Q0_DEG, float).copy() for s in SIDES}
        home_tcp = {s: self.models[s].tcp(home[s])[0] + self.biases[s] for s in SIDES}
        return home, home_tcp

    def envelope(self, settings, home, home_tcp, travel_mm, joint_travel_deg,
                 envelope_cls=DualEnvelope, boundary_tol_mm=0.0):
        env = envelope_cls(
            sim=self.sim, bridge=self.bridge, models=self.models, biases=self.biases,
            watch=Watch(settings.safety), home_deg=home, home_tcp_mm=home_tcp,
            travel_mm=travel_mm, joint_travel_deg=joint_travel_deg,
        )
        env.boundary_tol_mm = float(boundary_tol_mm)
        return env

    # ------------------------------------------------------------------ sim
    def run_sim(self, trace, side):
        s = self.fresh_settings()
        home, home_tcp = self.home_state()
        q = {k: v.copy() for k, v in home.items()}
        env = self.envelope(s, home, home_tcp, 1e6, 1e6)
        env.set_state(q)
        model = self.models[side]
        tcp0 = np.r_[model.tcp(q[side])[0], zyx_from_rot(model.tcp(q[side])[1])]
        planner = TargetFollower(s, model, tcp0)
        planner.cyl = UnclampedSimulationRange()
        hand = MountedLeader(VirtualRBY1Arm(side, s, tcp0[:3].copy()), tcp0[:3].copy(),
                             self.rig.rotation(side), leader_to_world=LEADER_TO_WORLD)
        trial = mj.MjData(self.sim.model)
        run = Run("sim")
        was_engaged = False
        for k in range(len(trace.t)):
            env.set_state(q)
            tcp = np.r_[model.tcp(q[side])[0], zyx_from_rot(model.tcp(q[side])[1])]
            raw = int(trace.raw[k])
            pressed = ((raw >> 8) & 255) == 1
            goal = hand.update(trace.q[k], raw)
            engaged = bool(hand.clutch.engaged and pressed)
            if engaged and not was_engaged:
                run.segments += 1
            if not engaged:
                goal = tcp[:3].copy()
                planner.hold()
                planner.target = tcp[:3].copy()
            stop, dt_ms = "", 0.0
            if engaged:
                t0 = time.perf_counter()
                plan = planner.plan(goal, tcp, q[side])
                dt_ms = (time.perf_counter() - t0) * 1000
                if plan.stop:
                    stop = str(plan.stop)
                    planner.hold()
                else:
                    measured_yaw = wrap_deg(tcp[5] - planner.rpy0[2])
                    dyaw = wrap_deg(plan.yaw - measured_yaw)
                    dq = model.predict(q[side], np.asarray(plan.target, float) - tcp[:3], dyaw_deg=dyaw)
                    if not np.isfinite(dq).all():
                        stop = "non-finite joint increment"
                        planner.hold()
                    else:
                        accepted, reason = validate_teleop_step(
                            self.sim, trial, self.addresses, side, np.radians(dq), self.joint_ids)
                        if reason is not None:
                            stop = reason
                            planner.hold()
                        else:
                            planner.apply(plan)
                            q[side] = q[side] + np.asarray(dq, float)
            _record(run, np.r_[model.tcp(q[side])[0], zyx_from_rot(model.tcp(q[side])[1])],
                    goal, planner.target, engaged, stop, dt_ms)
            was_engaged = engaged
        return run, s

    # ------------------------------------------------------------- physical
    def run_physical(self, trace, side, profile, travel_mm, joint_travel_deg,
                     enforce_envelope=True, envelope_cls=DualEnvelope, boundary_tol_mm=0.0):
        s = self.fresh_settings()
        limits = apply_operating_profile(s, **{k: v for k, v in profile.items() if k != "travel_mm"})
        watch = Watch(s.safety)
        home, home_tcp = self.home_state()
        q = {k: v.copy() for k, v in home.items()}
        env = self.envelope(s, home, home_tcp, travel_mm, joint_travel_deg, envelope_cls, boundary_tol_mm)
        model = self.models[side]
        p0, rot0 = model.tcp(q[side])
        home_side = np.r_[p0, zyx_from_rot(rot0)]
        workspace = ApprovedRange(home_tcp[side], travel_mm)
        hand = MountedLeader(VirtualRBY1Arm(side, s, home_side[:3].copy()), home_side[:3].copy(),
                             self.rig.rotation(side), leader_to_world=LEADER_TO_WORLD)
        run = Run("physical")
        previous_target, previous_step = None, np.zeros(3)
        blocked, was_engaged, rearm_start = False, False, None
        for k in range(len(trace.t)):
            env.set_state(q)
            tcp = np.r_[model.tcp(q[side])[0], zyx_from_rot(model.tcp(q[side])[1])]
            raw = int(trace.raw[k])
            pressed = ((raw >> 8) & 255) == 1
            goal = hand.update(trace.q[k], raw)
            engaged = bool(hand.clutch.engaged and pressed)
            if not pressed:
                blocked, previous_target, previous_step = False, None, np.zeros(3)
                engaged = False
            if engaged and not was_engaged:
                run.segments += 1
                previous_target = tcp[:3].copy()
                previous_step = np.zeros(3)
            stop, dt_ms = "", 0.0
            if engaged and not blocked:
                t0 = time.perf_counter()
                cand = plan_candidate(previous_target, goal, tcp[:3], q[side], model, workspace,
                                      limits, watch, previous_step, profile["lead_mm"])
                dt_ms = (time.perf_counter() - t0) * 1000
                reason = cand.reason
                if reason is None and enforce_envelope:
                    info = env.candidate(q, side, cand.dq)
                    reason = next((r for r in (info["measured_stop"], info["predicted_stop"],
                                               info["envelope"], info["clearance"]) if r), None)
                if reason is not None:
                    stop, blocked = str(reason), True
                    if rearm_start is None:
                        rearm_start = k
                else:
                    previous_step = np.asarray(cand.target, float) - previous_target
                    previous_target = np.asarray(cand.target, float).copy()
                    q[side] = q[side] + cand.dq
                    if rearm_start is not None:
                        run.rearm_cycles.append(k - rearm_start)
                        rearm_start = None
            elif engaged and blocked:
                stop = "blocked until clutch release"
            tgt = previous_target if previous_target is not None else tcp[:3]
            _record(run, np.r_[model.tcp(q[side])[0], zyx_from_rot(model.tcp(q[side])[1])],
                    goal, tgt, engaged, stop, dt_ms)
            was_engaged = engaged
        return run, s


def _record(run, tcp, goal, target, engaged, stop, dt_ms):
    run.tcp.append(np.asarray(tcp, float).copy())
    run.goal.append(np.asarray(goal, float).copy())
    run.target.append(np.asarray(target, float).copy())
    run.engaged.append(bool(engaged))
    run.stop.append(stop or "")
    run.compute_ms.append(dt_ms)


def stop_breakdown(run):
    counts = {}
    for r in run.stop:
        if r:
            c = categorize(r)
            counts[c] = counts.get(c, 0) + 1
    return counts


def full_summary(run, settings, period):
    out = summarize(run, period)
    out["yaw_span_deg"] = yaw_span_deg(run)
    out["cylinder_outside_samples"] = cylinder_violations(run, settings)
    out["stop_breakdown"] = stop_breakdown(run)
    return out
