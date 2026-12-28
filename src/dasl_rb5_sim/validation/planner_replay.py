"""Offline replay of the simulation planner and the physical planner.

Both planners get the same leader trace, the same initial follower joints and
the same plant model: q <- q + dq, where dq is the Jacobian prediction of the
step each planner accepted. Nothing here connects to hardware or transmits.

Known structural differences are kept, not removed, so the comparison shows
them:
  sim      TargetFollower (follow_base yaw), UnclampedSimulationRange, upstream
           speed/accel caps, the planner holds and re-arms automatically.
  physical plan_step with an ApprovedRange sphere, profile-lowered caps,
           a Cartesian lead check and a joint-lead check, and a rejected step
           stops the stream until the clutch is released and pressed again.
"""

from dataclasses import dataclass, field
import time

import numpy as np

from dasl_rb5_sim._teleop.follow import TargetFollower
from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
from dasl_rb5_sim._teleop.mapping import Limits, plan_step
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.control.dual_cycle import apply_operating_profile, plan_candidate
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.safety.dual_envelope import ApprovedRange

class UnclampedSimulationRange:
    """Same contract as examples/dual_cb06_ready_teleop.UnclampedSimulationRange."""

    @staticmethod
    def clamp(position):
        return np.asarray(position, dtype=float).copy()


LEADER_TO_WORLD = np.array([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
])


@dataclass
class Trace:
    """Leader input for one arm. q is (N, 7) radians; raw is (N,) tool register."""
    t: np.ndarray
    q: np.ndarray
    raw: np.ndarray


@dataclass
class Run:
    name: str
    tcp: list = field(default_factory=list)        # follower TCP after each cycle (mm, rpy deg)
    goal: list = field(default_factory=list)       # leader goal in base frame (mm)
    target: list = field(default_factory=list)     # commanded target (mm), or previous target when held
    engaged: list = field(default_factory=list)
    stop: list = field(default_factory=list)       # stop/reject reason per cycle, or ""
    margins: list = field(default_factory=list)    # Watch margins (J5, shoulder, J3, joint limit, joint#)
    compute_ms: list = field(default_factory=list)
    segments: int = 0
    rearm_cycles: list = field(default_factory=list)


def synthetic_trace(seconds=12.0, period=0.02, q0_leader=None):
    """Clutch pressed 1-4 s and 5.5-9 s with leader motion; released in between."""
    n = int(seconds / period)
    t = np.arange(n) * period
    base = np.zeros(7) if q0_leader is None else np.asarray(q0_leader, float)
    q = np.tile(base, (n, 1))
    amp = np.array([0.25, 0.15, 0.0, 0.25, 0.0, 0.10, 0.0])
    freq = np.array([0.20, 0.13, 0.0, 0.31, 0.0, 0.17, 0.0])
    phase = t[:, None] * freq[None, :] * 2 * np.pi
    q = q + amp * np.sin(phase)
    pressed = ((t >= 1.0) & (t < 4.0)) | ((t >= 5.5) & (t < 9.0))
    raw = np.where(pressed, 1 << 8, 0).astype(np.int64)
    return Trace(t=t, q=q, raw=raw)


def trace_from_demo_csv(path, arm="right"):
    """Build a Trace from a recordings/leader_inputs CSV (degree columns per arm)."""
    import csv
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("seq") and not r.get("issue"):
                rows.append(r)
    if not rows:
        raise ValueError(f"no usable leader rows in {path}")
    prefix = f"{arm}_joint_"
    keys = [f"{prefix}{i}_deg" for i in range(7)]
    t = np.array([float(r["time_s"]) for r in rows])
    q = np.deg2rad(np.array([[float(r[k]) for k in keys] for r in rows]))
    raw_key = f"raw_{arm}"
    raw = np.array([int(float(r[raw_key])) for r in rows], dtype=np.int64)
    return Trace(t=t, q=q, raw=raw)


def trace_from_csv(path, side="R"):
    """Build a Trace from a leader_diagnostics CSV (J0..J6 for one arm)."""
    import csv
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("seq"):
                rows.append(r)
    if not rows:
        raise ValueError(f"no leader rows in {path}")
    keys = {
        "R": ["J0_Shoulder_Pitch_R", "J1_Shoulder_Roll_R", "J2_Shoulder_Yaw_R", "J3_Elbow_R",
              "J4_Wrist_Yaw1_R", "J5_Wrist_Pitch_R", "J6_Wrist_Yaw2_R"],
        "L": ["J7_Shoulder_Pitch_L", "J8_Shoulder_Roll_L", "J9_Shoulder_Yaw_L", "J10_Elbow_L",
              "J11_Wrist_Yaw1_L", "J12_Wrist_Pitch_L", "J13_Wrist_Yaw2_L"],
    }[side]
    raw_key = "raw_right" if side == "R" else "raw_left"
    t = np.array([float(r["time_s"]) for r in rows])
    q = np.array([[float(r[k]) for k in keys] for r in rows])
    raw = np.array([int(float(r[raw_key])) for r in rows], dtype=np.int64)
    return Trace(t=t, q=q, raw=raw)


def _tcp_of(model, q_deg):
    p, rot = model.tcp(q_deg)
    return np.r_[p, zyx_from_rot(rot)]


def _clutch_pressed(raw):
    return ((int(raw) >> 8) & 0xFF) == 1


def _record(run, tcp, goal, target, engaged, stop, margins, dt_ms):
    run.tcp.append(np.asarray(tcp, float).copy())
    run.goal.append(np.asarray(goal, float).copy())
    run.target.append(np.asarray(target, float).copy())
    run.engaged.append(bool(engaged))
    run.stop.append(stop or "")
    run.margins.append(np.asarray(margins, float).copy() if margins is not None else np.full(5, np.nan))
    run.compute_ms.append(dt_ms)


def run_sim(trace, side="right", config="configs/real.yaml", q0_deg=None, offset_mm=(0, 0, 0)):
    """Simulation-style planner: TargetFollower with unclamped range."""
    from dasl_rb5_sim.paths import REPO
    s, _ = load_settings(REPO / config, real=True)
    model = RB5Model(np.asarray(offset_mm, float))
    q = np.asarray(q0_deg, float).copy()
    tcp0 = _tcp_of(model, q)
    planner = TargetFollower(s, model, tcp0)
    planner.cyl = UnclampedSimulationRange()
    hand = MountedLeader(VirtualRBY1Arm(side, s, tcp0[:3].copy()), tcp0[:3].copy(),
                         np.eye(3), leader_to_world=LEADER_TO_WORLD)
    run = Run("sim")
    was_engaged = False
    rearm_start = None
    for k in range(len(trace.t)):
        q_leader = trace.q[k]
        raw = int(trace.raw[k])
        tcp = _tcp_of(model, q)
        goal = hand.update(q_leader, raw)
        engaged = bool(hand.clutch.engaged and _clutch_pressed(raw))
        if engaged and not was_engaged:
            run.segments += 1
        if not engaged:
            goal = tcp[:3].copy()
            planner.hold()
            planner.target = tcp[:3].copy()
        stop = ""
        margins = None
        dt_ms = 0.0
        if engaged:
            t0 = time.perf_counter()
            plan = planner.plan(goal, tcp, q)
            dt_ms = (time.perf_counter() - t0) * 1000
            margins = (plan.margins if hasattr(plan, "margins") else None)
            if plan.stop:
                stop = str(plan.stop)
                planner.hold()
            else:
                dq = model.predict(q, np.asarray(plan.target, float) - tcp[:3], dyaw_deg=0.0)
                if not np.isfinite(dq).all():
                    stop = "non-finite joint increment"
                    planner.hold()
                else:
                    planner.apply(plan)
                    q = q + np.asarray(dq, float)
            if rearm_start is not None and not stop:
                run.rearm_cycles.append(k - rearm_start)
                rearm_start = None
        if stop and rearm_start is None:
            rearm_start = k
        _record(run, _tcp_of(model, q), goal, planner.target, engaged, stop, margins, dt_ms)
        was_engaged = engaged
    return run


def run_physical(trace, side="right", config="configs/real.yaml", q0_deg=None, offset_mm=(0, 0, 0),
                 profile=None):
    """Physical-style planner: plan_candidate with the approved sphere and profile caps."""
    from dasl_rb5_sim.paths import REPO
    s, _ = load_settings(REPO / config, real=True)
    if profile is None:
        profile = dict(
            speed_mm_s=min(s.mapping.speed_mm_s, s.mapping.speed_tangential_mm_s),
            accel_mm_s2=s.mapping.accel_mm_s2,
            joint_speed_deg_s=float(np.min(np.asarray(s.safety.joint_speed_deg_per_cycle)) / s.servo.period_s),
            lead_mm=float(s.mapping.lead_per_step * s.mapping.speed_mm_s * s.servo.period_s),
        )
    profile = dict(profile)
    travel_mm = float(profile.pop("travel_mm", 150.0))
    limits = apply_operating_profile(s, **profile)
    watch = Watch(s.safety)
    model = RB5Model(np.asarray(offset_mm, float))
    q = np.asarray(q0_deg, float).copy()
    home = _tcp_of(model, q)
    workspace = ApprovedRange(home[:3], travel_mm)
    hand = MountedLeader(VirtualRBY1Arm(side, s, home[:3].copy()), home[:3].copy(),
                         np.eye(3), leader_to_world=LEADER_TO_WORLD)
    run = Run("physical")
    previous_target = None
    previous_step = np.zeros(3)
    blocked = False        # after a rejected step, the clutch must be released first
    was_engaged = False
    rearm_start = None
    for k in range(len(trace.t)):
        q_leader = trace.q[k]
        raw = int(trace.raw[k])
        tcp = _tcp_of(model, q)
        pressed = _clutch_pressed(raw)
        goal = hand.update(q_leader, raw)
        engaged = bool(hand.clutch.engaged and pressed)
        if not pressed:
            blocked = False
            previous_target = None
            previous_step = np.zeros(3)
            engaged = False
        if engaged and not was_engaged:
            run.segments += 1
            previous_target = tcp[:3].copy()
            previous_step = np.zeros(3)
        stop = ""
        dt_ms = 0.0
        if engaged and not blocked:
            t0 = time.perf_counter()
            cand = plan_candidate(previous_target, goal, tcp[:3], q, model, workspace, limits, watch,
                                  previous_step, profile["lead_mm"])
            dt_ms = (time.perf_counter() - t0) * 1000
            if cand.reason is not None:
                stop = cand.reason
                blocked = True
                if rearm_start is None:
                    rearm_start = k
            else:
                previous_step = np.asarray(cand.target, float) - previous_target
                previous_target = np.asarray(cand.target, float).copy()
                q = q + cand.dq
                if rearm_start is not None:
                    run.rearm_cycles.append(k - rearm_start)
                    rearm_start = None
        elif engaged and blocked:
            stop = "blocked until clutch release"
        _record(run, _tcp_of(model, q), goal, previous_target if previous_target is not None else tcp[:3],
                engaged, stop, None, dt_ms)
        was_engaged = engaged
    return run


def cylinder_violations(run, settings):
    """Count TCP samples outside the configured cylinder (settings.range)."""
    from dasl_rb5_sim._teleop.kinematics import CylinderRange
    cyl = CylinderRange.from_settings(settings.range)
    p = np.asarray(run.tcp)[:, :3]
    return int(sum(np.linalg.norm(cyl.clamp(x) - x) > 1e-6 for x in p))


def summarize(run, period):
    tcp = np.asarray(run.tcp)[:, :3]
    goal = np.asarray(run.goal)
    target = np.asarray(run.target)
    eng = np.asarray(run.engaged, bool)
    out = {"name": run.name, "segments": run.segments, "cycles_engaged": int(eng.sum())}
    if eng.sum() > 2:
        lag = np.linalg.norm(goal[eng] - target[eng], axis=1)
        out["cartesian_lag_mm_max"] = float(lag.max())
        out["cartesian_lag_mm_mean"] = float(lag.mean())
        # Speed and acceleration only across consecutive engaged cycles, so
        # re-anchoring at release or re-press is not counted as motion.
        both = eng[1:] & eng[:-1]
        step = np.linalg.norm(np.diff(target, axis=0), axis=1)
        v = step[both] / period
        out["target_speed_mm_s_max"] = float(v.max()) if v.size else 0.0
        triple = both[:-1] & both[1:]          # three engaged cycles in a row
        a = np.abs(np.diff(step))[triple] / period**2
        out["target_accel_mm_s2_max"] = float(a.max()) if a.size else 0.0
        dg = np.diff(goal, axis=0)
        dt = np.diff(target, axis=0)
        mask = both & (np.linalg.norm(dg, axis=1) > 1e-6) & (np.linalg.norm(dt, axis=1) > 1e-6)
        if mask.any():
            cos = np.sum(dg[mask] * dt[mask], axis=1) / (np.linalg.norm(dg[mask], axis=1) * np.linalg.norm(dt[mask], axis=1))
            out["direction_cos_min"] = float(cos.min())
            out["direction_cos_mean"] = float(cos.mean())
    stops = [s for s in run.stop if s]
    out["stop_cycles"] = len(stops)
    out["stop_reasons"] = sorted(set(stops))[:6]
    out["rearm_cycles"] = run.rearm_cycles
    out["workspace_radius_max_mm"] = float(np.linalg.norm(tcp, axis=1).max())
    out["compute_ms_mean"] = float(np.mean(run.compute_ms))
    out["compute_ms_max"] = float(np.max(run.compute_ms))
    released = ~eng
    if released.any():
        moved = np.linalg.norm(np.diff(target, axis=0), axis=1)[released[1:]]
        out["target_motion_while_released_mm"] = float(moved.sum()) if moved.size else 0.0
    return out


def compare(trace, period=0.02, q0_deg=(0.0, 0.0, 90.0, 0.0, 90.0, 0.0), side="right", profile=None):
    sim = run_sim(trace, side=side, q0_deg=q0_deg)
    phys = run_physical(trace, side=side, q0_deg=q0_deg, profile=profile)
    return summarize(sim, period), summarize(phys, period)


def yaw_span_deg(run):
    """Span of the tool yaw (rz) over engaged cycles, unwrapped."""
    rz = np.unwrap(np.radians(np.asarray(run.tcp)[:, 5]))
    eng = np.asarray(run.engaged, bool)
    if eng.sum() < 2:
        return 0.0
    return float(np.degrees(rz[eng].max() - rz[eng].min()))


def run_matrix(trace, q0_deg, profiles, side="right", config="configs/real.yaml"):
    """Sim run plus one physical run per (name, profile). Returns {name: summary}."""
    from dasl_rb5_sim.paths import REPO
    s, _ = load_settings(REPO / config, real=True)
    period = float(s.servo.period_s)
    out = {}
    sim = run_sim(trace, side=side, config=config, q0_deg=q0_deg)
    out["sim"] = dict(summarize(sim, period), yaw_span_deg=yaw_span_deg(sim),
                      cylinder_outside_samples=cylinder_violations(sim, s))
    for name, prof in profiles.items():
        run = run_physical(trace, side=side, config=config, q0_deg=q0_deg, profile=prof)
        out[name] = dict(summarize(run, period), yaw_span_deg=yaw_span_deg(run),
                         cylinder_outside_samples=cylinder_violations(run, s))
    return out
