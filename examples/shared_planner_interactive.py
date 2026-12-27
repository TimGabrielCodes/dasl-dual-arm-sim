"""Interactive MuJoCo test: RB-Y1 leaders drive simulated RB5 followers.

Simulation only. Nothing is sent to any RB5 controller. CB06 is read once per
arm at startup on the read-only telemetry port. The command port is never opened.

Configurations (--config). Each sets defaults that can be overridden:

  physical    Sphere workspace, commissioning profile, DualEnvelope (strict).
  shared      Sphere workspace, commissioning profile, ToleranceEnvelope
              (sphere test forgives 1e-3 mm of excess).
  rectangular Rectangular workspace, commissioning profile. The box is
              +/-150 mm left/right (world X), +/-150 mm forward/backward
              (world Y), +/-50 mm up/down (world Z), centred on each
              follower's startup TCP, in workstation coordinates.

Independent choices (override the config defaults, to isolate their effects):

  --workspace {sphere,rectangular}
  --profile   {commissioning,original}
              commissioning: the approved values given on the command line.
              original: the unmodified configs/sim.yaml limits (the baseline's).

Every cycle is supervised by Taeuk's plan_step (through plan_candidate), joint
and singularity margins (Watch), joint travel, the workspace, and workstation,
inter-arm and self-contact clearance (GeometryGate inside the envelope). A
rejection latches that arm until its clutch is released, and the line names the
constraint that caused it. Planner limits that clamp a cycle are shown as
RESTRICTED on the FOLLOW line.

The working baseline is not wrapped here. Run it directly:
  .venv/bin/python examples/compare_workstation_teleop.py
"""

import argparse
import time
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np

from dasl_rb5_sim._teleop.kinematics import RB5Model
from dasl_rb5_sim._teleop.mapping import Limits
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.adapters.workstation import MountedLeader
from dasl_rb5_sim.control.dual_cycle import apply_operating_profile, plan_candidate
from dasl_rb5_sim.hardware.cb06_health import assess_cb06
from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.safety.dual_envelope import ApprovedRange, DualEnvelope
from dasl_rb5_sim.safety.rectangular_workspace import (  # shared with the physical path
    AXIS_LABELS,
    AXIS_NAMES,
    RECT_HALF_MM,
    RectangularRange,
)
from dasl_rb5_sim.validation.shared_planner import ToleranceEnvelope

# Reused unchanged from the working example, as the baseline does.
from dual_cb06_ready_teleop import LeaderGate

SIDES = ("left", "right")
CB06_IPS = {"left": "10.0.2.6", "right": "10.0.2.7"}
LEADER_TO_WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SHARED_BOUNDARY_TOL_MM = 1e-3
RECT_BOUNDARY_TOL_MM = 1e-3
TEST_HOME_DEG = (0.0, 0.0, 105.0, 0.0, 90.0, 0.0)

FLAG_TEXT = {
    "speed": "position speed cap",
    "accel": "acceleration cap",
    "lead": "Cartesian lead cap",
    "range": "workspace clamp",
    "jspeed": "joint speed cap",
    "j5slow": "J5 slow zone (advisory)",
    "shslow": "shoulder slow zone (advisory)",
    "elslow": "elbow slow zone (advisory)",
    "jlslow": "joint-limit slow zone (advisory)",
    "yspeed": "yaw speed cap",
    "yrange": "yaw range clamp",
    "ylead": "yaw lead cap",
}

CONFIGS = {
    "physical": {"workspace": "sphere", "profile": "commissioning"},
    "shared": {"workspace": "sphere", "profile": "commissioning"},
    "rectangular": {"workspace": "rectangular", "profile": "commissioning"},
}
WORKSPACES = ("sphere", "rectangular")
PROFILES = ("commissioning", "original")


def resolve(config, workspace=None, profile=None):
    """Return the workspace, profile and envelope class for a configuration."""
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    base = CONFIGS[config]
    ws = workspace or base["workspace"]
    prof = profile or base["profile"]
    if ws not in WORKSPACES or prof not in PROFILES:
        raise ValueError(f"unknown workspace {ws!r} or profile {prof!r}")
    if ws == "rectangular":
        return {"workspace": ws, "profile": prof, "envelope": RectangularEnvelope,
                "boundary_tol_mm": RECT_BOUNDARY_TOL_MM}
    if config == "shared":
        return {"workspace": ws, "profile": prof, "envelope": ToleranceEnvelope,
                "boundary_tol_mm": SHARED_BOUNDARY_TOL_MM}
    return {"workspace": ws, "profile": prof, "envelope": DualEnvelope,
            "boundary_tol_mm": 0.0}


class RectangularEnvelope(DualEnvelope):
    """DualEnvelope with the sphere test replaced by the rectangular box.

    Joint travel, stop margins, display limits and clearance checks are the
    parent's own. The sphere is disabled for this call only (travel = inf), and
    the box is checked along the same sampled step.
    """

    def __init__(self, *args, rotations, half_mm=RECT_HALF_MM, boundary_tol_mm=RECT_BOUNDARY_TOL_MM, **kwargs):
        super().__init__(*args, **kwargs)
        self.rect = {s: RectangularRange(self.home_tcp[s], rotations[s], half_mm) for s in SIDES}
        self.boundary_tol_mm = float(boundary_tol_mm)

    def candidate(self, q_deg, side, dq_deg):
        saved = self.travel_mm
        self.travel_mm = float("inf")
        try:
            info = super().candidate(q_deg, side, dq_deg)
        finally:
            self.travel_mm = saved
        q = {s: np.asarray(q_deg[s], dtype=float) for s in SIDES}
        dq = np.asarray(dq_deg, dtype=float)
        if dq.shape == (6,) and np.isfinite(dq).all():
            for fraction in np.linspace(0.0, 1.0, 6):
                reasons = self.rect[side].violations(
                    self.fk(side, q[side] + fraction * dq), tol_mm=self.boundary_tol_mm
                )
                if reasons:
                    info["envelope"] = "; ".join(filter(None, [info["envelope"], reasons[0]]))
                    break
        return info


def restriction_notes(workspace_range, goal, flags):
    """Names of the constraints that restricted this cycle (empty if none)."""
    notes = []
    if workspace_range is not None:
        notes.extend(workspace_range.violations(goal))
    for key, active in (flags or {}).items():
        if active and key != "range":
            notes.append(FLAG_TEXT.get(key, key))
    if flags and flags.get("range") and workspace_range is None:
        notes.append(FLAG_TEXT["range"])
    return notes


def load_sim_settings():
    """Same settings as the baseline's Preview (configs/sim.yaml, azimuth unlocked)."""
    settings, _ = load_settings(REPO / "configs/sim.yaml")
    settings.mapping.lock_azimuth = False
    settings.mapping.frame_yaw_deg = 0.0
    return settings


def read_cb06_startup(side, ip, attempts=3):
    """One validated, read-only CB06 state for startup. Returns joints in degrees."""
    channel = CompleteChannel(ip, 5001)
    try:
        for _ in range(attempts):
            packet = channel.request_data(0.2)
            if packet is None:
                continue
            health = assess_cb06(packet.sdata, active=False)
            if not health.state_ok:
                raise RuntimeError(f"{side} CB06 ({ip}) not ready: {health.reasons}")
            if not health.real_mode:
                raise RuntimeError(f"{side} CB06 ({ip}) is not in real mode")
            q = np.asarray(packet.sdata.jnt_ang, dtype=float).reshape(-1)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise RuntimeError(f"{side} CB06 ({ip}) joint vector invalid")
            return q
        raise RuntimeError(f"{side} CB06 ({ip}) unavailable: no valid frame")
    finally:
        channel.close()


def _bridge(sim):
    from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge

    return RB5TelemetryBridge(sim)


class Session:
    """Simulated followers, leader mapping and per-cycle supervision.

    Joint state is kept in CB06 degrees, the convention DualEnvelope expects.
    choice is the dict returned by resolve(). profile is the commissioning
    values dict, or None for the original profile.
    """

    def __init__(self, choice, sim, rig, startup_deg, profile, travel_mm, joint_travel_deg,
                 tcp_offsets=None, biases=None, planner_sphere_mm=None, strict_envelope=False):
        # planner_sphere_mm: when set, the planner clamps to the sphere inside the box, as
        # the physical path does. Experiment 2 leaves it None (box-only planner).
        # tcp_offsets: per-arm flange-frame TCP offsets (mm). biases: per-arm FK bias (mm).
        # Both default to zero, which is the Experiment 2 reference frame.
        self.choice = choice
        self.sim = sim
        self.rig = rig
        self.settings = load_sim_settings()
        if choice["profile"] == "commissioning":
            self.limits = apply_operating_profile(
                self.settings,
                speed_mm_s=profile["speed"],
                accel_mm_s2=profile["accel"],
                joint_speed_deg_s=profile["joint_speed"],
                lead_mm=profile["lead"],
            )
            self.lead_mm = profile["lead"]
        else:
            # Unmodified upstream limits. The lead check uses the planner's own cap.
            self.limits = Limits(self.settings)
            self.lead_mm = self.limits.max_lead_mm
        self.watch = Watch(self.settings.safety)
        offsets = tcp_offsets or {s: np.zeros(3) for s in SIDES}
        self.bias = {s: np.asarray((biases or {}).get(s, np.zeros(3)), float).copy() for s in SIDES}
        self.models = {s: RB5Model(np.asarray(offsets[s], float).copy()) for s in SIDES}
        self.q = {s: np.asarray(startup_deg[s], dtype=float).copy() for s in SIDES}
        self.home_tcp = {s: self.tcp(s) for s in SIDES}
        rotations = {s: rig.rotation(s) for s in SIDES}
        if choice["workspace"] == "rectangular" and planner_sphere_mm is not None:
            from dasl_rb5_sim.safety.rectangular_workspace import CombinedWorkspace

            self.ranges = {s: CombinedWorkspace(self.home_tcp[s], rotations[s], planner_sphere_mm)
                           for s in SIDES}
        elif choice["workspace"] == "rectangular":
            self.ranges = {s: RectangularRange(self.home_tcp[s], rotations[s]) for s in SIDES}
        else:
            self.ranges = {s: ApprovedRange(self.home_tcp[s], travel_mm) for s in SIDES}
        env_kwargs = dict(
            sim=sim,
            bridge=_bridge(sim),
            models=self.models,
            biases={s: self.bias[s].copy() for s in SIDES},
            watch=self.watch,
            home_deg={s: self.q[s].copy() for s in SIDES},
            home_tcp_mm=self.home_tcp,
            travel_mm=travel_mm,
            joint_travel_deg=joint_travel_deg,
        )
        self.last_envelope = {}  # per-arm verdict of the most recent envelope check
        if strict_envelope:
            # Physical-path envelope: strict DualEnvelope sphere, no tolerance. The planner
            # still clamps to sphere-inside-box (planner_sphere_mm), as the physical path does.
            self.env = DualEnvelope(**env_kwargs)
        elif choice["workspace"] == "rectangular":
            self.env = choice["envelope"](rotations=rotations, boundary_tol_mm=choice["boundary_tol_mm"],
                                          **env_kwargs)
        else:
            self.env = choice["envelope"](**env_kwargs)
            if choice["boundary_tol_mm"]:
                self.env.boundary_tol_mm = choice["boundary_tol_mm"]

        arms = {arm.side: arm for arm in sim.arms}
        self.leader_ids = {s: np.asarray(arms[s].leader, dtype=int) for s in SIDES}
        self.gates = {s: LeaderGate(sim.model, self.leader_ids[s], side=s) for s in SIDES}
        self.hands = {}
        self.prev_target = {s: self.home_tcp[s].copy() for s in SIDES}
        self.prev_step = {s: np.zeros(3) for s in SIDES}
        self.blocked = {s: False for s in SIDES}
        self.last_status = {}
        # Most recent accepted proposal per side (target mm, dq deg, planner flags).
        # Recorded only; the simulation does not read it.
        self.last_proposal = {}

        # Startup refuses any non-finite pose, then any pose with a stop or display reason.
        for s in SIDES:
            if not np.isfinite(self.q[s]).all():
                raise RuntimeError(f"startup pose for {s} is non-finite")
        bad = {s: r for s, r in self.env.set_state(self.q).items() if r}
        if bad:
            raise RuntimeError(f"startup pose rejected: {bad}")

    def tick(self, frame):
        """Process one leader frame. Returns {side: status text}."""
        out = {}
        for s in SIDES:
            angles = np.asarray(frame.q[0] if s == "left" else frame.q[1], dtype=float)
            raw = int(frame.raw_left if s == "left" else frame.raw_right)
            issue = self.gates[s].check(angles, raw)
            if issue:
                self.hands.pop(s, None)
                out[s] = f"HOLD | {issue}"
                continue
            self.sim.data.qpos[self.sim.model.jnt_qposadr[self.leader_ids[s]]] = angles
            pressed = (raw >> 8) & 255
            tcp = self.tcp(s)
            if s not in self.hands or not pressed:
                self.hands[s] = MountedLeader(
                    VirtualRBY1Arm(s, self.settings, tcp.copy()), tcp.copy(),
                    self.rig.rotation(s), leader_to_world=LEADER_TO_WORLD,
                )
            # Every cycle feeds the clutch (released reads arm it), as in Preview.
            goal = np.asarray(self.hands[s].update(angles, raw), dtype=float)
            if not pressed:
                # Release is the only thing that clears a block.
                self.blocked[s] = False
                self.prev_target[s] = tcp.copy()
                self.prev_step[s] = np.zeros(3)
                out[s] = "RELEASED"
                continue
            if self.blocked[s]:
                out[s] = "BLOCKED | release clutch to resume"
                continue
            if not self.hands[s].clutch.engaged:
                self.prev_target[s] = tcp.copy()
                self.prev_step[s] = np.zeros(3)
                out[s] = "PRESSED, CLUTCH NOT YET ENGAGED"
                continue
            reason, notes = self._plan_and_check(s, goal, tcp)
            if reason is not None:
                self.blocked[s] = True
                out[s] = f"BLOCKED | {reason}"
                continue
            out[s] = "FOLLOW" + (f" | RESTRICTED: {'; '.join(notes)}" if notes else "")
        self.env.set_state(self.q)
        return out

    def tcp(self, s):
        """Measured TCP of side s in base mm: model FK plus the startup bias."""
        return self.models[s].tcp(self.q[s])[0].copy() + self.bias[s]

    def _plan_and_check(self, s, goal, tcp):
        """Return (blocking reason or None, restriction notes)."""
        cand = plan_candidate(
            self.prev_target[s], goal, tcp, self.q[s], self.models[s],
            self.ranges[s], self.limits, self.watch, self.prev_step[s], self.lead_mm,
        )
        flags = getattr(cand.plan, "flags", None) if cand.plan is not None else None
        ws = self.ranges[s] if isinstance(self.ranges[s], RectangularRange) else None
        notes = restriction_notes(ws, goal, flags)
        if cand.reason is not None:
            return cand.reason, notes
        info = self.env.candidate(self.q, s, cand.dq)
        self.last_envelope[s] = info
        for key in ("measured_stop", "predicted_stop", "envelope", "clearance"):
            if info[key]:
                return f"{key}: {info[key]}", notes
        target = np.asarray(cand.target, dtype=float)
        self.last_proposal[s] = (target.copy(), np.asarray(cand.dq, dtype=float).copy(), flags)
        self.prev_step[s] = target - self.prev_target[s]
        self.prev_target[s] = target.copy()
        self.q[s] = self.q[s] + np.asarray(cand.dq, dtype=float)
        return None, notes


class SyntheticLeader:
    """TEST ONLY stand-in for HardwareLeaderSource. Never used for operation."""

    def __init__(self, period_s=0.02):
        self.period = period_s
        self.seq = 0
        self.t0 = time.monotonic()

    def latest(self):
        t = time.monotonic() - self.t0
        self.seq += 1
        q = np.zeros((2, 7))
        q[1, 0] = 0.15 * np.sin(0.5 * t)
        press = (1 if (t % 6.0) > 1.0 else 0) << 8
        return SimpleNamespace(q=q, raw_left=press, raw_right=press, seq=self.seq)


def run(args, choice):
    from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
    from dasl_rb5_sim.simulation import Simulation

    profile = None
    if choice["profile"] == "commissioning":
        profile = {"speed": args.speed, "accel": args.accel,
                   "joint_speed": args.joint_speed, "lead": args.lead}
    rig = DASLWorkstation()
    print(f"===== SHARED PLANNER INTERACTIVE ({args.config}) =====")
    print(f"Workspace: {choice['workspace']} | Profile: {choice['profile']}")
    print("Simulation only. RB5 transmission: DISABLED. Command port: not opened.")

    if args.test_startup:
        startup = {s: np.asarray(TEST_HOME_DEG, dtype=float) for s in SIDES}
        print("TEST ONLY: synthetic startup pose, not a CB06 read.")
    else:
        startup = {s: read_cb06_startup(s, CB06_IPS[s]) for s in SIDES}
    for s in SIDES:
        print(f"{s.upper()} startup deg: {np.round(startup[s], 3)}", flush=True)

    with ExitStack() as stack:
        sim = Simulation(viewer=not args.headless, workstation=rig, workstation_clearance=0.020)
        session = Session(choice, sim, rig, startup, profile, args.travel, args.joint_travel)
        if args.test_leader:
            leader = SyntheticLeader(session.settings.servo.period_s)
            print("TEST ONLY: synthetic leader, not RB-Y1 hardware.")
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
        next_report = 0.0
        while (tick < args.ticks) if args.headless else sim.is_running():
            start = time.monotonic()
            for s, text in session.tick(leader.latest()).items():
                if session.last_status.get(s) != text or (text.startswith("FOLLOW") and start >= next_report):
                    tcp = np.round(session.models[s].tcp(session.q[s])[0], 1)
                    print(f"{s.upper()} {text} | simulated TCP mm {tcp}", flush=True)
                    session.last_status[s] = text
            if start >= next_report:
                next_report = start + 0.5
            if not args.headless:
                sim.render()
            tick += 1
            time.sleep(max(0.0, period - (time.monotonic() - start)))
        print(f"Finished after {tick} cycles. No RB5 commands were sent.", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulation-only interactive shared-planner test.")
    ap.add_argument("--config", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--workspace", choices=WORKSPACES, help="override the config's workspace shape")
    ap.add_argument("--profile", choices=PROFILES, help="override the config's motion profile")
    ap.add_argument("--speed", type=float, help="commissioning: speed, mm/s")
    ap.add_argument("--accel", type=float, help="commissioning: acceleration, mm/s^2")
    ap.add_argument("--joint-speed", type=float, help="commissioning: joint speed, deg/s")
    ap.add_argument("--lead", type=float, help="commissioning: Cartesian lead per cycle, mm")
    ap.add_argument("--travel", type=float, default=25.0, help="sphere radius, mm (sphere workspace only)")
    ap.add_argument("--joint-travel", type=float, required=True, help="approved joint travel, deg")
    ap.add_argument("--headless", action="store_true", help="no viewer (offline checks)")
    ap.add_argument("--ticks", type=int, default=200, help="cycles to run when headless")
    ap.add_argument("--test-leader", action="store_true", help="TEST ONLY: synthetic leader")
    ap.add_argument("--test-startup", action="store_true", help="TEST ONLY: synthetic startup pose")
    args = ap.parse_args(argv)

    choice = resolve(args.config, workspace=args.workspace, profile=args.profile)
    if choice["profile"] == "commissioning":
        missing = [n for n in ("speed", "accel", "joint_speed", "lead")
                   if getattr(args, n) is None]
        if missing:
            ap.error("commissioning profile needs --speed --accel --joint-speed --lead "
                     f"(missing: {', '.join('--' + m.replace('_', '-') for m in missing)})")
    run(args, choice)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C. No RB5 commands were sent.", flush=True)
