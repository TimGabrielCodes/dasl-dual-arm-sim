#!/usr/bin/env python3
"""Direct dual RB5 planning and stream lifecycle; no simulated scene.

Default transport is recording-only. Live planning defaults to the existing
DASL rectangular workspace. Physical transmission additionally requires
the existing MuJoCo clearance checks and Taeuk joint limits.
No simulated follower control, viewer, physics stepping or controller
configuration changes.
"""
import argparse
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import json
import os
import queue
import sys
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

SIDES = ("left", "right")
PERIOD = 0.020
MAX_AGE = 0.050
TRAVEL_MM = 25.0
JOINT_TRAVEL_DEG = 20.0
LEAD_MM = 2.0
PHYSICAL_TRANSMISSION_IMPLEMENTED = True
ARM_SELECTIONS = {"left": ("left",), "right": ("right",), "both": SIDES}


def selected_sides(arm):
    if arm not in ARM_SELECTIONS:
        raise ValueError(f"unknown arm selection {arm!r}; use left, right or both")
    return ARM_SELECTIONS[arm]


def arm_from_args(args, environ=None):
    environ = os.environ if environ is None else environ
    requested = getattr(args, "arm", None)
    arm = str(environ.get("DASL_ARM", "both") if requested is None else requested).strip().lower()
    selected_sides(arm)
    return arm


def check_selected_clutches(pressed, selected):
    for side in SIDES:
        if pressed[side] and side not in selected:
            raise RuntimeError(f"{side} arm is not enabled for this test; release its clutch")


@dataclass(frozen=True)
class OperatingProfile:
    """A single profile for both followers, bounded by the existing dual caps."""
    speed_mm_s: float = 20.0
    accel_mm_s2: float = 100.0
    joint_speed_deg_s: float = 20.0
    travel_mm: float = TRAVEL_MM
    joint_travel_deg: float = JOINT_TRAVEL_DEG
    lead_mm: float = LEAD_MM

    def __post_init__(self):
        for field, _, cap in PROFILE_FIELDS:
            value = getattr(self, field)
            if not np.isfinite(value) or not 0 < value <= cap:
                raise ValueError(f"{field} must be finite and in (0, {cap:g}]")


PROFILE_FIELDS = (
    ("speed_mm_s", "DASL_SPEED_MM_S", 20.0),
    ("accel_mm_s2", "DASL_ACCEL_MM_S2", 100.0),
    ("joint_speed_deg_s", "DASL_JOINT_SPEED_DEG_S", 20.0),
    ("travel_mm", "DASL_TRAVEL_MM", TRAVEL_MM),
    ("joint_travel_deg", "DASL_JOINT_TRAVEL_DEG", JOINT_TRAVEL_DEG),
    ("lead_mm", "DASL_LEAD_MM", LEAD_MM),
)


def profile_from_args(args, environ=None):
    environ = os.environ if environ is None else environ
    values = {}
    for field, env, default in PROFILE_FIELDS:
        requested = getattr(args, field, None)
        values[field] = float(environ.get(env, default) if requested is None else requested)
    return OperatingProfile(**values)


def upstream_settings(root=None):
    from dasl_rb5_sim._teleop.settings import load_settings
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    upstream = root / "external/rb5-lunchbox-packing/configs"
    real, robot = upstream / "real.yaml", upstream / "robot.yaml"
    for path in (real, robot):
        if not path.is_file():
            raise FileNotFoundError(f"Upstream configuration missing: {path}")
    settings, _ = load_settings(real, real=True, robot_path=robot)
    if not np.isclose(settings.servo.period_s, PERIOD):
        raise ValueError("expected upstream 20 ms servo period")
    return settings


@dataclass(frozen=True)
class ReferenceProfile:
    """Caps derived from the locally installed upstream YAML."""
    speed_mm_s: float
    tangential_speed_mm_s: float
    accel_mm_s2: float
    joint_caps_deg_s: tuple
    lead_mm: float
    travel_mm: float = TRAVEL_MM
    joint_travel_deg: float = JOINT_TRAVEL_DEG

    def __post_init__(self):
        vals = np.asarray((self.speed_mm_s, self.tangential_speed_mm_s,
                           self.accel_mm_s2, self.lead_mm, self.travel_mm,
                           self.joint_travel_deg, *self.joint_caps_deg_s), float)
        if (len(self.joint_caps_deg_s) != 6 or not np.isfinite(vals).all()
                or np.any(vals <= 0) or self.travel_mm > TRAVEL_MM
                or self.joint_travel_deg > JOINT_TRAVEL_DEG):
            raise ValueError("invalid reference profile")


def reference_profile(settings, args):
    """Keep upstream directional and per-joint caps; flags can only lower them."""
    m = settings.mapping
    if not np.isclose(settings.servo.period_s, PERIOD):
        raise ValueError("reference profile requires 50 Hz")
    def lower(requested, limit, name):
        value = float(limit if requested is None else requested)
        if not np.isfinite(value) or not 0 < value <= limit + 1e-9:
            raise ValueError(f"{name} must be in (0, {limit:g}]")
        return value
    speed = lower(getattr(args, "speed_mm_s", None), m.speed_mm_s, "radial speed")
    tangential = lower(getattr(args, "tangential_speed_mm_s", None),
                       m.speed_tangential_mm_s, "tangential speed")
    accel = lower(getattr(args, "accel_mm_s2", None), m.accel_mm_s2, "acceleration")
    caps = np.asarray(settings.safety.joint_speed_deg_per_cycle, float) / PERIOD
    requested_joints = getattr(args, "joint_caps_deg_s", None)
    uniform = getattr(args, "joint_speed_deg_s", None)
    if requested_joints is not None and uniform is not None:
        raise ValueError("choose --joint-speed or --joint-speeds, not both")
    if requested_joints is not None:
        caps = np.array([lower(v, c, f"J{i+1} speed") for i,(v,c) in enumerate(zip(requested_joints,caps))])
    elif uniform is not None:
        uniform = lower(uniform, max(caps), "uniform joint speed ceiling")
        caps = np.minimum(caps, uniform)
    lead = lower(getattr(args, "lead_mm", None),
                 m.lead_per_step * max(speed, tangential) * PERIOD, "target lead")
    return ReferenceProfile(speed, tangential, accel, tuple(caps), lead,
        lower(getattr(args, "travel_mm", None), TRAVEL_MM, "offline Cartesian envelope"),
        lower(getattr(args, "joint_travel_deg", None), JOINT_TRAVEL_DEG, "offline joint envelope"))


def reference_at_speed(profile, speed):
    """Scale radial AND tangential speeds proportionally for a speed sweep."""
    return replace(profile, speed_mm_s=speed,
                   tangential_speed_mm_s=profile.tangential_speed_mm_s*speed/profile.speed_mm_s)


def configured_limits(settings, profile):
    if isinstance(profile, ReferenceProfile):
        from dasl_rb5_sim._teleop.mapping import Limits
        m = settings.mapping
        caps = np.asarray(settings.safety.joint_speed_deg_per_cycle, float)
        requested = np.asarray(profile.joint_caps_deg_s, float)*PERIOD
        if (profile.speed_mm_s > m.speed_mm_s + 1e-9
                or profile.tangential_speed_mm_s > m.speed_tangential_mm_s + 1e-9
                or profile.accel_mm_s2 > m.accel_mm_s2 + 1e-9
                or np.any(requested > caps + 1e-9)
                or profile.lead_mm > m.lead_per_step*max(m.speed_mm_s,m.speed_tangential_mm_s)*PERIOD + 1e-9):
            raise ValueError("reference override exceeds upstream configuration")
        m.speed_mm_s = profile.speed_mm_s
        m.speed_tangential_mm_s = profile.tangential_speed_mm_s
        m.accel_mm_s2 = profile.accel_mm_s2
        m.lead_per_step = min(m.lead_per_step, profile.lead_mm /
                             (max(m.speed_mm_s,m.speed_tangential_mm_s)*PERIOD))
        settings.safety.joint_speed_deg_per_cycle = np.minimum(caps, requested).tolist()
        return Limits(settings)
    from dasl_rb5_sim.control.dual_cycle import apply_operating_profile
    return apply_operating_profile(settings, speed_mm_s=profile.speed_mm_s,
        accel_mm_s2=profile.accel_mm_s2, joint_speed_deg_s=profile.joint_speed_deg_s,
        lead_mm=profile.lead_mm)


def workspace_from_args(args, environ=None):
    environ = os.environ if environ is None else environ
    requested = getattr(args, "workspace", None)
    # Preserve earlier benchmark and explicit commissioning travel flags.
    explicit_travel = getattr(args, "travel_mm", None) is not None or "DASL_TRAVEL_MM" in environ
    if requested is None:
        requested = "commissioning" if explicit_travel or getattr(args, "benchmark", False) else "rectangular"
    if requested == "rectangular" and explicit_travel:
        raise ValueError("--travel/DASL_TRAVEL_MM is a spherical cap; unset it in rectangular mode")
    if requested not in ("rectangular", "commissioning"):
        raise ValueError("unknown workspace")
    return requested


def workspace_factory(rotations, profile, mode):
    from dasl_rb5_sim.safety.rectangular_workspace import RectangularRange
    if mode == "rectangular":
        return lambda side, p: RectangularRange(p, rotations[side])
    if mode == "commissioning":
        # Equivalent to CombinedWorkspace: radius <= 25 mm fits inside the
        # original +/-150/+/-150/+/-50 mm box. Avoid its incidental MuJoCo import.
        class CommissioningRange:
            def __init__(self, p, rotation):
                self.origin = vector(p, 3)
                self.box = RectangularRange(p, rotation)
            def clamp(self, p):
                d = vector(p, 3) - self.origin
                return self.box.clamp(self.origin + d * min(1., profile.travel_mm / max(np.linalg.norm(d), 1e-12)))
        return lambda side, p: CommissioningRange(p, rotations[side])
    raise ValueError("unknown workspace")


def workspace_label(profile, workspace):
    if workspace == "rectangular":
        from dasl_rb5_sim.safety.rectangular_workspace import RECT_HALF_MM
        return f"rectangular world XYZ +/-{RECT_HALF_MM} mm (no spherical radius)"
    return f"commissioning radius {profile.travel_mm:g} mm"


def print_profile(profile, limits, *, physical=False, workspace="commissioning", clearance=False, settings=None):
    print("===== OPERATING PROFILE =====")
    print(f"Maximum TCP speed: {profile.speed_mm_s:g} mm/s")
    print(f"Maximum acceleration: {profile.accel_mm_s2:g} mm/s²")
    if isinstance(profile, ReferenceProfile):
        print(f"Maximum tangential TCP speed: {profile.tangential_speed_mm_s:g} mm/s")
        print(f"Maximum joint speeds: {np.round(profile.joint_caps_deg_s, 3)} deg/s")
    else:
        print(f"Maximum joint speed: {profile.joint_speed_deg_s:g} deg/s (requested cap)")
    print(f"Effective joint caps: {np.round(limits.max_dq_deg / PERIOD, 3)} deg/s")
    print(f"Cartesian envelope: {workspace_label(profile, workspace)}")
    print(f"Joint envelope: {profile.joint_travel_deg:g} deg")
    print(f"Maximum target lead: {profile.lead_mm:g} mm (requested cap)")
    print(f"Effective planner lead: {limits.max_lead_mm:g} mm")
    print(f"Control frequency: {1/PERIOD:g} Hz")
    if physical:
        print(f"Timing: {PERIOD*1000:g} ms nominal; Taeuk send gap "
              f"{settings.safety.max_gap_s*1000:g} ms; "
              f"stop at {settings.safety.max_late_cycles} consecutive late cycles")
    else:
        print("Timing policy: strict 20 ms (recording benchmark)")
    print("Transmission: " + ("REQUESTED | lab joint-box and geometry gates required" if physical
                              else "DISABLED (recording only)"), flush=True)
    print("Clearance: " + ("existing headless GeometryGate" if clearance else "NOT EVALUATED"), flush=True)


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise RuntimeError(f"invalid {size}-component vector")
    return a.copy()


def mounts(path):
    data = json.loads(Path(path).read_text())
    def rotation(value):
        a = np.asarray(value, float)
        if (a.shape != (3, 3) or not np.isfinite(a).all()
                or not np.allclose(a.T @ a, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(a), 1.0, atol=1e-6)):
            raise ValueError("invalid mounting rotation")
        return a
    return rotation(data["leader_to_world"]), {
        s: rotation(data["base_to_world"][s]) for s in SIDES
    }


class RecordingBackend:
    """Memory only; deliberately has no socket, controller or RB5 object."""
    def __init__(self):
        self.counts = dict(begin=0, send=0, end=0, stop=0)
        self.last = None
        self.fail = set()  # regression fault injection only

    def _event(self, kind):
        self.counts[kind] += 1
        if kind in self.fail:
            raise RuntimeError(f"injected {kind} failure")

    def begin_streaming(self):
        self._event("begin")

    def send_servo(self, xyz, rpy):
        self._event("send")
        self.last = (vector(xyz, 3), vector(rpy, 3))

    def check_errors(self):
        if "check" in self.fail:
            raise RuntimeError("injected check failure")

    def end_streaming(self):
        # Record release: never resend a target after the operator releases.
        self._event("end")

    def emergency_stop(self):
        self._event("stop")


class CoordinatedStop:
    """Stream lifecycle shared by every cycle; accepts memory sinks only."""
    physical = False
    def __init__(self, backends=None, *, arm="both"):
        self.selected = selected_sides(arm)
        self.backends = backends or {s: RecordingBackend() for s in SIDES}
        if set(self.backends) != set(SIDES) or any(
            type(b) is not RecordingBackend for b in self.backends.values()
        ):
            raise ValueError("only two in-memory recording backends are supported")
        self.active = set()
        self.fault = None

    def begin(self, side):
        if side not in self.selected:
            raise RuntimeError(f"{side}: arm not selected")
        if self.fault:
            raise RuntimeError(f"latched fault: {self.fault}")
        if side not in self.active:
            self.backends[side].begin_streaming()
            self.active.add(side)

    def send(self, side, xyz, rpy):
        if side not in self.selected:
            raise RuntimeError(f"{side}: arm not selected")
        if self.fault or side not in self.active:
            raise RuntimeError("stream not active")
        self.backends[side].send_servo(xyz, rpy)
        self.backends[side].check_errors()

    def release(self, side):
        if side in self.active:
            self.backends[side].end_streaming()
            self.active.remove(side)

    def trip(self, reason):
        if self.fault is not None:
            return
        self.fault = str(reason)
        failures = []
        for side in SIDES:
            try:
                self.backends[side].emergency_stop()
            except BaseException as exc:
                failures.append(f"{side}: {exc}")
        self.active.clear()
        if failures:
            raise RuntimeError("RECORDED STOP FAILURE: " + "; ".join(failures))


class CommissionedEnvelope:
    """Lab-owned, prevalidated joint boxes and profile ceilings.

    The Cartesian product of the two boxes must be approved for the full
    cell, including tools, obstacles, asynchronous arm motion and stopping.
    This is an additional software check, not a safety-rated interlock.
    No built-in/default physical envelope is supplied.
    """
    def __init__(self, data, arm, profile, workspace="commissioning"):
        from dasl_rb5_sim.hardware.tcp_config import ARM_IPS
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise ValueError("invalid commissioned envelope schema")
        self.approval_id = data.get("approval_id")
        if not isinstance(self.approval_id, str) or not self.approval_id.strip():
            raise ValueError("lab approval ID required")
        self.arm = arm
        caps = data.get("modes", {}).get(arm)
        if not isinstance(caps, dict):
            raise ValueError(f"lab envelope does not authorize mode {arm}")
        if workspace not in ("commissioning", "rectangular"):
            raise ValueError("unknown workspace")
        if caps.get("workspace", "commissioning") != workspace:
            raise ValueError(f"{arm}: lab envelope does not authorize the {workspace} workspace")
        self.workspace = workspace
        self.profile = profile
        self.bounds = {}
        if set(data.get("arms", {})) != set(SIDES):
            raise ValueError("both commissioned joint boxes required")
        for side in SIDES:
            spec = data["arms"][side]
            if spec.get("ip") != ARM_IPS[side]:
                raise ValueError(f"{side}: commissioned controller IP mismatch")
            lo, hi = vector(spec["q_min_deg"], 6), vector(spec["q_max_deg"], 6)
            if np.any(lo >= hi) or np.any(lo < -360.) or np.any(hi > 360.):
                raise ValueError(f"{side}: invalid commissioned joint bounds")
            self.bounds[side] = (lo, hi)
        if isinstance(profile, ReferenceProfile):
            tangent = profile.tangential_speed_mm_s
            joints = np.asarray(profile.joint_caps_deg_s)
        else:
            tangent = profile.speed_mm_s
            joints = np.repeat(profile.joint_speed_deg_s, 6)
        requested = dict(radial_mm_s=profile.speed_mm_s, tangential_mm_s=tangent,
                         accel_mm_s2=profile.accel_mm_s2, lead_mm=profile.lead_mm,
                         joint_travel_deg=profile.joint_travel_deg)
        if workspace == "commissioning":
            requested["travel_mm"] = profile.travel_mm
        for key, value in requested.items():
            cap = float(caps[key])
            if not np.isfinite(cap) or cap <= 0 or value > cap+1e-9:
                raise ValueError(f"{arm}: {key} outside lab-approved ceiling")
        joint_caps = vector(caps["joint_speed_deg_s"], 6)
        if np.any(joint_caps <= 0) or np.any(joints > joint_caps+1e-9):
            raise ValueError(f"{arm}: joint speeds outside lab-approved ceilings")
        self.speed_bar = float(caps["speed_bar_max"])
        if not np.isfinite(self.speed_bar) or not 0 < self.speed_bar <= 0.1:
            raise ValueError("invalid approved controller speed bar")

    @classmethod
    def load(cls, path, arm, profile, workspace="commissioning"):
        envelope = cls(json.loads(Path(path).read_text()), arm, profile, workspace)
        if envelope.approval_id == "MOCK TEST ONLY":
            raise ValueError("test envelope cannot authorize hardware")
        return envelope

    def check_q(self, side, q):
        lo, hi = self.bounds[side]
        q = vector(q, 6)
        if np.any(q < lo) or np.any(q > hi):
            raise RuntimeError(f"{side}: outside commissioned joint box")

    def check_observations(self, observations):
        for side in SIDES:
            obs = observations[side]
            self.check_q(side, obs.q)
            self.check_q(side, obs.q_ref)
            if not np.isfinite(obs.speed_bar) or not 0 < obs.speed_bar <= self.speed_bar+1e-9:
                raise RuntimeError(f"{side}: speed bar exceeds approved ceiling")


class HeadlessClearance:
    """Use the installed DASL collision model and GeometryGate, not a simulation loop.

    Scene construction occurs once. Every check seeds both measured followers
    in controller coordinates, then uses the existing 0.05-degree sampling.
    This is an extra software check, not a safety-rated interlock or proof of
    separation during arbitrary asynchronous motion or stopping.
    """
    def __init__(self, rotations):
        import mujoco as mj
        from dasl_rb5_sim.scenes.aligned import make_scene
        from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
        from dasl_rb5_sim.safety.arm_monitor import ArmMonitor
        from dasl_rb5_sim.safety.collision import WorkstationMonitor
        from dasl_rb5_sim.safety.dual_envelope import GeometryGate
        from dasl_rb5_sim.hardware.joint_coordinates import cb06_to_simulation_radians
        rig = DASLWorkstation()
        for side in SIDES:
            if not np.allclose(rotations[side], rig.rotation(side), atol=1e-8):
                raise RuntimeError(f"{side}: mount configuration differs from clearance model")
        model, _, pairs = make_scene(rig=rig)
        # Same ordered names as the installed adapters/channel.py JOINTS.
        names = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
        ids = {s: np.array([model.joint(f"{s}_{n}").id for n in names], dtype=int) for s in SIDES}
        addresses = {s: model.jnt_qposadr[ids[s]] for s in SIDES}
        if (len(np.unique(np.concatenate(list(addresses.values())))) != 12
                or not all(np.all(model.jnt_limited[ids[s]]) for s in SIDES)
                or not all(np.all(model.jnt_type[ids[s]] == mj.mjtJoint.mjJNT_HINGE) for s in SIDES)):
            raise RuntimeError("invalid follower collision-model joint mapping")
        # GeometryGate only needs this subset of the original scene and bridge.
        scene = SimpleNamespace(model=model, data=mj.MjData(model), pairs=pairs,
            arm_monitor=ArmMonitor(model, None),
            workstation_monitor=WorkstationMonitor(model, limit=.020))
        bridge = SimpleNamespace(joint_ids=ids, qpos_addresses=addresses)
        self.scene, self.bridge = scene, bridge
        self.gate = GeometryGate(scene, bridge)
        self.convert = cb06_to_simulation_radians

    def validate(self, observations, increments):
        for side in SIDES:
            q = self.convert(vector(observations[side].q, 6))
            jl = self.scene.model.jnt_range[self.bridge.joint_ids[side]]
            if np.any(q < jl[:, 0]) or np.any(q > jl[:, 1]):
                raise RuntimeError(f"{side}: measured joints outside collision model limits")
            self.scene.data.qpos[self.bridge.qpos_addresses[side]] = q
        moving = {s: vector(dq, 6) for s, dq in increments.items()}
        if not moving:
            self.gate.validate_pair({})
            return
        # Preserve per-arm swept checks and the simultaneous dual sweep.
        for side, dq in moving.items():
            self.gate.validate(side, dq)
        if len(moving) == 2:
            self.gate.validate_pair(moving)


class PhysicalBackend:
    """Uses Taeuk's unmodified RB5 wrapper and its configured servo arguments.

    A successful SDK send is a submission, not an execution acknowledgement.
    Stop acknowledgement and fresh idle verification are separate.
    """
    def __init__(self, rb5, side):
        self.rb5, self.side = rb5, side
        self.counts = dict(begin=0, send=0, end=0, stop=0)
        from dasl_rb5_sim.hardware.tcp_config import check_reconfirmed_offset
        offset, rotation = rb5.tcp_offset()
        check_reconfirmed_offset(side, offset, rotation)

    def _success(self, result, operation):
        if result is None or result.type() != self.rb5.rb.ReturnType.Success:
            raise RuntimeError(f"{self.side}: {operation} failed or unacknowledged")

    def begin_streaming(self):
        self.rb5.check_errors()
        self.rb5.begin_streaming()
        self.counts["begin"] += 1

    def send_servo(self, xyz, rpy):
        b = self.rb5
        result = b.robot.move_servo_l(b.rc, np.r_[vector(xyz, 3), vector(rpy, 3)],
                                      *b.servo_args, timeout=PERIOD,
                                      return_on_error=True)
        self._success(result, "servo submission")
        self.counts["send"] += 1

    def check_errors(self):
        self.rb5.check_errors()

    def request_stop(self):
        b = self.rb5
        b.robot.enable_waiting_ack(b.rc)
        result = b.robot.task_stop(b.rc, timeout=0.5, return_on_error=True)
        self._success(result, "task_stop")
        self.counts["stop"] += 1


class PhysicalLifecycle:
    """Nonblocking per-arm release; faults dispatch stops to all selected arms.

    Only one thread ever uses an arm's backend at a time: stop starts after
    the main cycle has finished its last submission, and blocks new sends
    until acknowledged and fresh idle samples are observed.
    """
    physical = True
    def __init__(self, arm, backends, envelope=None, clock=time.monotonic,
                 clearance=None, joint_limits=None):
        self.selected = selected_sides(arm)

        if set(backends) != set(self.selected):
            raise ValueError("physical backends do not match selection")

        if envelope is not None and envelope.arm != arm:
            raise ValueError("physical envelope does not match selection")

        if envelope is None and clearance is None:
            raise ValueError("physical mode requires MuJoCo clearance")

        self.backends = backends
        self.envelope = envelope
        self.clearance = clearance
        self.joint_limits = (
            np.asarray(joint_limits, dtype=float)
            if joint_limits is not None else None
        )
        self.clock = clock
        self.active = set()
        self.stopping = {}
        self.stop_errors = {}
        self.fault = None

    def begin(self, side):
        if self.fault or side not in self.selected or side in self.stopping:
            raise RuntimeError(f"{side}: stream not permitted")
        if side not in self.active:
            self.active.add(side)  # Include uncertain begin failures in fault-stop.
            self.backends[side].begin_streaming()

    def send(self, side, xyz, rpy):
        if self.fault or side not in self.active or side in self.stopping:
            raise RuntimeError(f"{side}: stream not permitted")
        self.backends[side].send_servo(xyz, rpy)
        self.backends[side].check_errors()

    def _request_stop(self, side):
        if side in self.stopping:
            return
        from concurrent.futures import Future
        future = Future()
        self.active.discard(side)
        status = SimpleNamespace(future=future, deadline=self.clock()+3.0,
                                 last_idle_at=None, idle_count=0)
        self.stopping[side] = status
        def worker():
            try:
                self.backends[side].request_stop()
                future.set_result(self.clock())
            except BaseException as exc:
                future.set_exception(exc)
        threading.Thread(target=worker, name=f"{side}-task-stop", daemon=True).start()

    def release(self, side):
        if side in self.active:
            self._request_stop(side)

    def trip(self, reason):
        if self.fault is None:
            self.fault = str(reason)
            for side in self.selected:
                self._request_stop(side)

    def _poll_stops(self, observations):
        now = self.clock()
        for side, st in list(self.stopping.items()):
            if now > st.deadline:
                self.stop_errors[side] = "stop/idle verification timeout"
                continue
            if not st.future.done():
                continue
            try:
                acknowledged = st.future.result()
            except BaseException as exc:
                self.stop_errors[side] = str(exc)
                continue
            obs = observations.get(side)
            if obs is None or obs.received <= acknowledged:
                continue
            # Duplicate packets cannot count as two independent fresh samples.
            if (0 <= now-obs.received <= MAX_AGE and obs.robot_state == 1
                    and obs.health.ok and obs.health.tracking_error_deg <= .1):
                if st.last_idle_at != obs.received:
                    st.last_idle_at = obs.received
                    st.idle_count += 1
                if st.idle_count >= 2:
                    del self.stopping[side]
            else:
                st.idle_count = 0
                st.last_idle_at = None

    def observe(self, observations):
        self._poll_stops(observations)
        if self.stop_errors:
            raise RuntimeError(f"STOP NOT CONFIRMED: {self.stop_errors}")
        if self.envelope is not None:
            # Preserve legacy regression behavior.
            self.envelope.check_observations(observations)
        else:
            # Use the installed MuJoCo joint limits directly.
            # Convert CB06 angles to simulation coordinates.
            for side in SIDES:
                obs = observations[side]

                if (
                    not np.isfinite(obs.speed_bar)
                    or not 0 < obs.speed_bar <= 0.100001
                ):
                    raise RuntimeError(
                        f"{side}: controller speed bar exceeds 0.1"
                    )

                joint_ids = self.clearance.bridge.joint_ids[side]
                bounds = self.clearance.scene.model.jnt_range[joint_ids]

                for label, raw in (
                    ("measured", obs.q),
                    ("reference", obs.q_ref),
                ):
                    if raw is None:
                        raise RuntimeError(
                            f"{side}: missing {label} joint telemetry"
                        )

                    raw_q = vector(raw, 6)

                    # Preserve the controller's unwrapped joint values.
                    # Use Taeuk's configured limits, not a new envelope.
                    if self.joint_limits is None:
                        raise RuntimeError(
                            "Physical joint limits not configured"
                        )
                    if np.any(np.abs(raw_q) > self.joint_limits):
                        raise RuntimeError(
                            f"{side}: {label} joints outside Taeuk limits"
                        )

                    q = self.clearance.convert(raw_q)

                    if (
                        np.any(q < bounds[:, 0])
                        or np.any(q > bounds[:, 1])
                    ):
                        raise RuntimeError(
                            f"{side}: {label} joints outside MuJoCo limits"
                        )

        for side in SIDES:
            obs = observations[side]
            allowed = (1,3) if side in self.active or side in self.stopping else (1,)
            if obs.robot_state not in allowed:
                raise RuntimeError(f"{side}: unexpected robot state {obs.robot_state}")

    def shutdown(self, latest):
        self.trip("operator shutdown")
        deadline = self.clock()+3.1
        while self.stopping and self.clock() <= deadline:
            try:
                observations = latest()
            except Exception:
                observations = {}
            self._poll_stops(observations)
            if self.stop_errors:
                # Continue polling peer stop, even if one side failed.
                if set(self.stopping) <= set(self.stop_errors):
                    break
            time.sleep(.01)
        if self.stopping or self.stop_errors:
            raise RuntimeError(f"STOP NOT CONFIRMED; pending={list(self.stopping)}, "
                               f"errors={self.stop_errors}; use cell's physical stop system")


@dataclass(frozen=True)
class Observation:
    q: np.ndarray
    tcp: np.ndarray
    received: float
    health: object
    q_ref: np.ndarray | None = None
    robot_state: int = 1
    speed_bar: float = .1
    tcp_ref: np.ndarray | None = None


def reference_state(obs, *, required=False):
    # Taeuk's StateReader.latest(): plan from jnt_ref and tcp_ref.
    # Legacy synthetic recording fixtures have no reference packet.
    if obs.q_ref is None and obs.tcp_ref is None and not required:
        return vector(obs.q, 6), vector(obs.tcp, 6)
    if obs.q_ref is None or obs.tcp_ref is None:
        raise RuntimeError("missing controller reference telemetry")
    return vector(obs.q_ref, 6), vector(obs.tcp_ref, 6)


def check_observation(side, obs, now):
    if not 0 <= now - obs.received <= MAX_AGE:
        raise RuntimeError(f"{side}: stale controller telemetry")
    if not obs.health.ok or obs.health.tracking_error_deg > 0.1:
        raise RuntimeError(f"{side}: controller/tracking fault {obs.health.reasons}")
    vector(obs.q, 6)
    vector(obs.tcp, 6)


def cycle_fk_model(model):
    """Cache only exact upstream flange transforms for one arm and cycle.

    Watch.shoulder_margin(), tcp() and jacobian() all use flange().
    Reuse the upstream calculation without changing any of those methods.
    Never cache telemetry, limit decisions or collision decisions.
    """
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    if type(model) is not RB5Model:
        return model
    cached = copy(model)
    flange = cached.flange
    dh = cached._dh
    transforms = {}
    matrices = {}

    def cached_dh(theta, d, a, alpha):
        # Upstream flange() supplies fixed Python numeric constants for d,
        # a and alpha. Preserve the scalar dtype and exact bits of theta.
        angle = np.asarray(theta)
        key = (angle.dtype.str, angle.tobytes(), d, a, alpha)
        if key not in matrices:
            matrices[key] = dh(theta, d, a, alpha).copy()
        return matrices[key].copy()

    cached._dh = cached_dh

    def cached_flange(q):
        a = np.asarray(q)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in transforms:
            transforms[key] = flange(q).copy()
        return transforms[key].copy()

    cached.flange = cached_flange
    return cached


class DirectLoop:
    """The same cycle for mocked regression and live read-only acquisition."""
    def __init__(self, settings, models, watch, limits, observations,
                 workspace_factory, hand_factory, idle_filter, *, profile=None, arm="both",
                 clock=time.monotonic, lifecycle=None, workspace="commissioning", clearance=None):
        from dasl_rb5_sim.hardware.tcp_config import startup_bias
        self.clock = clock
        self.profile = profile if profile is not None else OperatingProfile()
        self.workspace_mode = workspace
        if workspace not in ("commissioning", "rectangular"):
            raise ValueError("unknown workspace")
        self.clearance = clearance
        self.clearance_status = "NOT EVALUATED"
        self.settings = settings
        self.models, self.watch, self.limits = models, watch, limits
        self._cycle_models = None
        self.max_gap_s = float(settings.safety.max_gap_s)
        self.max_late_cycles = int(settings.safety.max_late_cycles)
        if not np.isfinite(self.max_gap_s) or self.max_gap_s < PERIOD or self.max_late_cycles < 1:
            raise ValueError("invalid upstream send timing settings")
        self.last_send = {}
        self.last_gap = {}
        self.late_cycles = 0
        self.hand_factory, self.idle_filter = hand_factory, idle_filter
        self.arm = arm
        self.selected = selected_sides(arm)
        self.lifecycle = lifecycle if lifecycle is not None else CoordinatedStop(arm=arm)
        if tuple(self.lifecycle.selected) != self.selected:
            raise ValueError("lifecycle selection mismatch")
        if self.lifecycle.physical:
            if clearance is None:
                raise RuntimeError(
                    "physical mode requires MuJoCo clearance gate"
                )

            if (
                self.lifecycle.envelope is not None
                and self.lifecycle.envelope.workspace != workspace
            ):
                raise RuntimeError("physical workspace mismatch")
            self.lifecycle.observe(observations)
        self.state = {}
        self.commands = 0
        self.cycles = 0
        self.last_seq = None
        self.last_proposed = {}
        self.last_pressed = None
        self.last_gate = "n/a"
        self.rejected_cycles = 0
        now = clock()
        for side in SIDES:
            o = observations[side]
            check_observation(side, o, now)
            q_ref, tcp_ref = reference_state(o, required=self.lifecycle.physical)
            p, rot = models[side].tcp(o.q)
            bias = startup_bias(side, p, rot, o.tcp[:3], o.tcp[3:])
            issue = watch.stop_reason(watch.margins(o.q, models[side]))
            if issue:
                raise RuntimeError(f"{side}: initial pose: {issue}")
            self.state[side] = SimpleNamespace(
                home_q=o.q.copy(), home=o.tcp[:3].copy(), bias=bias,
                target=tcp_ref[:3].copy(), rpy=tcp_ref[3:].copy(),
                previous=np.zeros(3), released=False, hand=None, goal=None,
                workspace=workspace_factory(side, o.tcp[:3]),
            )
            self._check_workspace(side, o.tcp[:3], "initial TCP")
            self._check_workspace(side, tcp_ref[:3], "initial reference TCP")
        self._check_clearance(observations, {})

    def _check_clearance(self, observations, increments):
        if self.clearance is None:
            if self.lifecycle.physical:
                raise RuntimeError("physical mode requires clearance gate")
            return
        self.clearance_status = "CHECKING"
        try:
            self.clearance.validate(observations, increments)
        except BaseException:
            self.clearance_status = "REJECTED"
            raise
        self.clearance_status = "CHECKED (sampled model)"

    def _check_workspace(self, side, position, description):
        """Use exactly the planner's existing workspace, not new numeric bounds."""
        position = vector(position, 3)
        clamped = vector(self.state[side].workspace.clamp(position.copy()), 3)
        if np.linalg.norm(clamped-position) > 1e-6:
            raise RuntimeError(f"{side}: {description} outside DASL workspace")

    def _check_frame(self, frame):
        from dasl_rb5_sim.hardware.cb06_health import assess_leader_frame
        ok, reason = assess_leader_frame(frame)
        if not ok or np.asarray(frame.q).shape != (2, 7):
            raise RuntimeError(f"leader frame invalid: {reason}")
        if not 0 <= self.clock() - frame.t_mono <= MAX_AGE:
            raise RuntimeError("stale leader frame")
        pressed = {}
        for side in SIDES:
            raw = int(getattr(frame, "raw_" + side))
            pressed[side] = bool((raw >> 8) & 255)
            if pressed[side] != bool(getattr(frame, "clutch_" + side)):
                raise RuntimeError(f"{side}: inconsistent clutch data")
        return pressed

    def _release(self, side, obs):
        st = self.state[side]
        self.lifecycle.release(side)
        self.last_send.pop(side, None)
        self.last_gap.pop(side, None)
        if not self.lifecycle.active:
            self.late_cycles = 0
        st.released = not (self.lifecycle.physical and side in self.lifecycle.stopping)
        st.hand = st.goal = None
        _, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        st.target = tcp_ref[:3].copy()
        st.previous = np.zeros(3)

    def _model(self, side):
        return self.models[side] if self._cycle_models is None else self._cycle_models[side]

    def _check_pose(self, side, obs, dq):
        """Keep existing non-geometric six-point kinematic envelope checks."""
        st, model = self.state[side], self._model(side)
        self._check_workspace(side, obs.tcp[:3], "reported TCP")
        for f in ((0.,) if not np.any(dq) else np.linspace(0., 1., 6)):
            q = obs.q + f * dq
            # Taeuk's existing joint/singularity margins apply in both modes.
            reason = self.watch.stop_reason(self.watch.margins(q, model))
            if reason:
                raise RuntimeError(f"{side}: {reason}")
            p, _ = model.tcp(q)
            if np.max(np.abs(q - st.home_q)) > self.profile.joint_travel_deg + 1e-8:
                raise RuntimeError(f"{side}: outside commissioning envelope (joint travel)")
            if (self.workspace_mode == "commissioning"
                    and np.linalg.norm(p + st.bias - st.home) > self.profile.travel_mm + 1e-8):
                raise RuntimeError(f"{side}: outside commissioning envelope (Cartesian radius)")
            self._check_workspace(side, p + st.bias, "sampled FK TCP")

    def _validated_increment(self, side, obs, target, dq_ref=None):
        # A planned increment starts at the controller reference; MuJoCo
        # must instead sweep from the measured joints to the predicted end.
        q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        target = vector(target, 3)
        self._check_workspace(side, target, "proposed TCP")
        self._check_workspace(side, tcp_ref[:3], "reference TCP")
        if (np.linalg.norm(target - tcp_ref[:3]) > self.profile.lead_mm + 1e-8
                or np.linalg.norm(target - obs.tcp[:3]) > self.profile.lead_mm + 1e-8):
            raise RuntimeError(f"{side}: excessive target lead")
        if dq_ref is None:
            # The target is frozen for this cycle. Recompute only its
            # prediction from the refreshed reference, without advancing
            # the mapper, acceleration state or target a second time.
            dq_ref = self._model(side).predict(q_ref, target - tcp_ref[:3], dyaw_deg=0.0)
        dq_ref = vector(dq_ref, 6)
        if np.any(np.abs(dq_ref) > self.limits.max_dq_deg + 1e-9):
            raise RuntimeError(f"{side}: excessive reference joint increment")
        measured_increment = q_ref + dq_ref - obs.q
        if obs.q_ref is not None:
            self._check_pose(side, replace(obs, q=q_ref, tcp=tcp_ref), dq_ref)
        self._check_pose(side, obs, measured_increment)
        return measured_increment

    def _refresh_dispatch(self, original, previous, refreshed, pending, moving):
        changed = False
        for side in SIDES:
            before, after = previous[side], refreshed[side]
            check_observation(side, after, self.clock())
            self._check_workspace(side, after.tcp[:3], "refreshed TCP")
            q0, tcp0 = reference_state(before, required=True)
            q1, tcp1 = reference_state(after, required=True)
            self._check_workspace(side, tcp1[:3], "refreshed reference TCP")
            different = any(not np.array_equal(a, b) for a, b in (
                (before.q, after.q), (before.tcp, after.tcp),
                (q0, q1), (tcp0, tcp1),
            ))
            if after.received < before.received or (different and after.received == before.received):
                raise RuntimeError(f"{side}: measured joints changed without new telemetry")
            if side not in moving:
                original_q, _ = reference_state(original[side], required=True)
                if (np.max(np.abs(after.q - original[side].q)) > .05
                        or np.max(np.abs(q1 - original_q)) > .05):
                    raise RuntimeError(f"{side}: stationary joints changed during planning")
            changed |= different
        if changed:
            increments = {}
            for side in SIDES:
                obs = refreshed[side]
                if side in pending:
                    increments[side] = self._validated_increment(side, obs, pending[side])
                else:
                    self._check_pose(side, obs, np.zeros(6))
            # Include both proposals, even if one was already submitted in
            # this cycle. Never reuse a sweep seeded at the old measured pose.
            self._check_clearance(refreshed, increments)
        return changed

    def _late(self, started, sides):
        now = self.clock()
        return any(now - self.last_send.get(s, started) > self.max_gap_s for s in sides)

    def _count_late(self):
        self.late_cycles += 1
        if self.late_cycles >= self.max_late_cycles:
            raise RuntimeError(f"{self.late_cycles} consecutive late send-gap cycles")

    def _freeze_pending(self, pending, moving, observations, sent=()):
        # No new stream may start during late recovery. Freeze the unsent
        # active targets; preserve any target already submitted this cycle.
        # Validate the resulting pair together before another submission.
        if (not moving or not moving.issubset(pending)
                or not moving.issubset(self.last_send)):
            raise RuntimeError("send-gap exceeded without a validated active hold")
        self._count_late()
        held = {s: (pending[s] if s in sent else self.state[s].target).copy()
                for s in pending if s in moving}
        increments = {}
        for side in SIDES:
            obs = observations[side]
            if side in held:
                increments[side] = self._validated_increment(side, obs, held[side])
            else:
                self._check_pose(side, obs, np.zeros(6))
        self._check_clearance(observations, increments)
        self.last_proposed = {s: target.copy() for s,target in held.items()}
        return held

    def cycle(self, frame, observations, latest=None, *, enforce_deadline=True,
              latest_observations=None, cycle_started=None):
        from dasl_rb5_sim.control.dual_cycle import plan_candidate
        if self.lifecycle.fault:
            raise RuntimeError(f"latched fault: {self.lifecycle.fault}")
        started = self.clock() if cycle_started is None else cycle_started
        self.last_proposed = {}
        self.last_pressed = None
        self.last_gate = "n/a"
        self.clearance_status = "NOT EVALUATED"
        try:
            self._cycle_models = {s: cycle_fk_model(self.models[s]) for s in SIDES}
            pressed = self._check_frame(frame)
            self.last_pressed = pressed.copy()
            check_selected_clutches(pressed, self.selected)
            new_frame = self.last_seq != frame.seq
            if self.last_seq is not None and frame.seq < self.last_seq:
                raise RuntimeError("leader sequence went backwards")
            self.last_seq = frame.seq
            if self.lifecycle.physical:
                if not enforce_deadline:
                    raise RuntimeError("physical deadline cannot be disabled")
                if latest is None or latest_observations is None:
                    raise RuntimeError("physical dispatch requires fresh clutch and telemetry reread")
                self.lifecycle.observe(observations)
            for side in SIDES:
                check_observation(side, observations[side], self.clock())
                if not pressed[side]:
                    self._release(side, observations[side])
            pending = {}
            increments = {}
            moving = set(self.lifecycle.active)
            if self.lifecycle.physical and not moving.issubset(self.last_send):
                raise RuntimeError("active stream lacks last successful submission")
            late = self.lifecycle.physical and self._late(started, moving)
            if late:
                self._count_late()
            for index, side in enumerate(SIDES):
                st, obs = self.state[side], observations[side]
                q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
                # Idle measured state still has to be valid.
                if side not in self.lifecycle.active:
                    self._check_pose(side, obs, np.zeros(6))
                if side not in self.selected:
                    continue  # Monitor peer state, but never map or plan it.
                angles = vector(frame.q[index], 7)
                raw = int(getattr(frame, "raw_" + side))
                if not pressed[side]:
                    if new_frame:
                        self.idle_filter(side, angles)
                    continue
                if self.lifecycle.physical and side in self.lifecycle.stopping:
                    st.released = False
                    continue
                if not st.released:
                    continue
                if new_frame:
                    if st.hand is None:
                        st.hand = self.hand_factory(side, tcp_ref[:3].copy())
                        st.hand.update(angles, raw & ~0xff00)
                        st.rpy = tcp_ref[3:].copy()
                    st.goal = vector(st.hand.update(angles, raw), 3)
                if st.hand is None or not st.hand.clutch.engaged:
                    if side in self.lifecycle.active:
                        raise RuntimeError(f"{side}: active stream lost clutch engagement")
                    continue
                if late:
                    if side in moving:
                        target = st.target.copy()
                        self.last_proposed[side] = target.copy()
                        pending[side] = target
                        increments[side] = self._validated_increment(side, obs, target)
                    continue
                if side not in self.lifecycle.active:
                    if np.linalg.norm(st.goal - tcp_ref[:3]) < 0.3:
                        continue
                    st.target = tcp_ref[:3].copy()
                    st.previous = np.zeros(3)
                candidate = plan_candidate(
                    st.target, st.goal, tcp_ref[:3], q_ref, self._model(side),
                    st.workspace, self.limits, self.watch, st.previous, self.profile.lead_mm,
                )
                if candidate.reason:
                    raise RuntimeError(f"{side}: {candidate.reason}")
                target, dq = vector(candidate.target, 3), vector(candidate.dq, 6)
                self.last_proposed[side] = target.copy()
                pending[side] = target
                increments[side] = self._validated_increment(side, obs, target, dq)
            if self.lifecycle.physical and not moving.issubset(pending):
                raise RuntimeError("active stream has no validated target")
            self._check_clearance(observations, increments)
            # Evaluate both proposals before recording either. Read the clutch
            # again to avoid dispatching after a release during planning.
            if latest is not None:
                current = self._check_frame(latest())
                self.last_pressed = current.copy()
                check_selected_clutches(current, self.selected)
                if current != pressed:
                    self.last_gate = "HOLD (clutch changed; proposals discarded)"
                    for side in SIDES:
                        if not current[side]:
                            self._release(side, observations[side])
                    return
            for side in SIDES:
                check_observation(side, observations[side], self.clock())
            if not self.lifecycle.physical and enforce_deadline and self.clock() - started > PERIOD:
                raise RuntimeError("20 ms recording cycle deadline exceeded")
            if self.lifecycle.physical and not late and self._late(started, pending):
                pending = self._freeze_pending(pending, moving, observations)
                late = True
            validated = observations
            sent = set()
            for side in tuple(pending):
                if side not in pending:
                    continue
                self.lifecycle.begin(side)
                if self.lifecycle.physical:
                    # Recheck freshness and clutch before EACH actual submission.
                    current = self._check_frame(latest())
                    self.last_pressed = current.copy()
                    check_selected_clutches(current, self.selected)
                    if current != pressed:
                        raise RuntimeError("clutch changed during physical dispatch")
                    refreshed = latest_observations()
                    self.lifecycle.observe(refreshed)
                    changed = self._refresh_dispatch(observations, validated, refreshed, pending, moving)
                    validated = refreshed
                    if changed:
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise RuntimeError("clutch changed during physical revalidation")
                    for peer in SIDES:
                        check_observation(peer, validated[peer], self.clock())
                    remaining = set(pending) - sent
                    if not late and self._late(started, remaining):
                        if side not in moving:
                            raise RuntimeError("send-gap exceeded during startup dispatch")
                        pending = self._freeze_pending(pending, moving, validated, sent)
                        late = True
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise RuntimeError("clutch changed during late hold validation")
                        for peer in SIDES:
                            check_observation(peer, validated[peer], self.clock())
                target = pending[side]
                send_started = self.clock()
                if self.lifecycle.physical and not late and self._late(started, set(pending)-sent):
                    raise RuntimeError("send-gap exceeded immediately before dispatch")
                self.lifecycle.send(side, target, self.state[side].rpy)
                if self.lifecycle.physical:
                    previous_send = self.last_send.get(side)
                    if previous_send is not None:
                        self.last_gap[side] = send_started - previous_send
                    self.last_send[side] = send_started
                moving.add(side)
                sent.add(side)
                self.commands += 1
                if self.lifecycle.physical and self.clock()-send_started > self.max_gap_s:
                    raise RuntimeError("physical submission exceeded configured send gap")
            if self.lifecycle.physical and not late:
                self.late_cycles = 0
            # Commit only after both records succeeded.
            for side, target in pending.items():
                st = self.state[side]
                st.previous = target - st.target
                st.target = target.copy()
            self.cycles += 1
            self.last_gate = ("SUBMITTED (joint-box and geometry checked)" if self.lifecycle.physical
                              else "ACCEPTED (geometry checked)" if self.clearance is not None
                              else "ACCEPTED (planner only)") if pending else "n/a"
            if late:
                self.last_gate = "HOLD (late send gap; unsent targets frozen and revalidated)"
        except BaseException as exc:
            self.last_gate = f"REJECTED: {exc}"
            self.rejected_cycles += 1
            self.lifecycle.trip(exc)
            raise
        finally:
            self._cycle_models = None

    def close(self):
        if self.lifecycle.physical or self.lifecycle.active:
            self.lifecycle.trip("operator shutdown")


class ReadOnlyPair:
    """One bounded data reader per arm so controller I/O does not serialize planning."""
    def __init__(self, factory, ips, *, physical=False):
        self.physical = physical
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.samples, self.errors = {}, {}
        self.threads = [
            threading.Thread(target=self._read, args=(s, factory, ips[s]), daemon=True)
            for s in SIDES
        ]

    def _read(self, side, factory, ip):
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06
        channel = None
        try:
            channel = factory(ip, 5001)
            while not self.stop.is_set():
                started = time.monotonic()
                packet = channel.request_data(MAX_AGE)
                received = time.monotonic()
                if packet is None or received - started > MAX_AGE:
                    raise RuntimeError("telemetry timeout")
                d = packet.sdata
                obs = Observation(vector(d.jnt_ang, 6), vector(d.tcp_pos, 6),
                                  received, assess_cb06(d, active=self.physical),
                                  vector(d.jnt_ref, 6), int(d.robot_state), float(d.default_speed),
                                  tcp_ref=vector(d.tcp_ref, 6))
                with self.lock:
                    self.samples[side] = obs
                self.stop.wait(0.005)
        except Exception as exc:
            with self.lock:
                self.errors[side] = str(exc)
        finally:
            if channel is not None:
                channel.close()

    def start(self):
        for t in self.threads:
            t.start()

    def latest(self, wait=False):
        deadline = time.monotonic() + (2.0 if wait else 0.0)
        while True:
            with self.lock:
                if self.errors:
                    raise RuntimeError(f"CB06 read failure: {self.errors}")
                if set(self.samples) == set(SIDES):
                    return dict(self.samples)
            if time.monotonic() >= deadline:
                raise RuntimeError("no fresh paired feedback")
            time.sleep(0.005)

    def close(self):
        self.stop.set()
        for t in self.threads:
            if t.ident is not None:
                t.join(timeout=1.0)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("read-only telemetry thread did not exit")


def guard_unopened_bus(bus):
    """Keep the upstream bus and read-only guard; skip closing a nonexistent serial handle."""
    close = bus.close
    missing = object()
    def close_if_opened():
        port = getattr(bus, "port", None)
        if getattr(port, "ser", missing) is None:
            return
        return close()
    bus.close = close_if_opened
    return bus


def load_live(profile, leader_port="/dev/rby1_leader_arm", *,
              physical=False, workspace="rectangular",
              check_clearance=False):
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim._teleop.safety import Watch
    from dasl_rb5_sim._teleop.leader import LeaderFilter
    from dasl_rb5_sim.hardware.tcp_config import ARM_IPS, verified_offset
    from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel
    from dasl_rb5_sim.inputs.leader_hardware import HardwareLeaderSource, DualRBY1Leader
    from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm, wrist_model, update_leader_filter
    from dasl_rb5_sim.adapters.workstation import MountedLeader
    root = Path(__file__).resolve().parents[1]
    settings = upstream_settings(root)
    settings.mapping.lock_azimuth = False
    settings.mapping.frame_yaw_deg = 0.0
    limits = configured_limits(settings, profile)
    L, R = mounts(root / "configs/direct_rb5_mounts.json")
    models = {s: RB5Model(verified_offset(s)) for s in SIDES}
    wrists = {s: wrist_model(s) for s in SIDES}
    filters = {s: LeaderFilter(settings.mapping.leader_deadband_mm,
                               settings.yaw.leader_deadband_deg,
                               settings.mapping.leader_filter_tau_s, PERIOD)
               for s in SIDES}
    def hand(side, p):
        return MountedLeader(
            VirtualRBY1Arm(side, settings, p.copy(), leader_filter=filters[side],
                           wrist=wrists[side]), p.copy(), R[side], leader_to_world=L)
    def idle(side, angles):
        update_leader_filter(filters[side], wrists[side], angles)
    clearance = HeadlessClearance(R) if physical or check_clearance else None
    return (settings, models, Watch(settings.safety), limits,
            workspace_factory(R, profile, workspace), hand, idle,
            ReadOnlyPair(CompleteChannel, ARM_IPS, physical=physical),
            HardwareLeaderSource(port_name=leader_port,
                bus_factory=lambda name: guard_unopened_bus(DualRBY1Leader(name))), clearance)


def diagnostic_lines(loop, observations, receipt, cycle_ms):
    """One line per arm. Never represent unvalidated clearance as accepted."""
    def array(a):
        return "n/a" if a is None else np.array2string(np.asarray(a),
                 precision=2, separator=",", max_line_width=1000)
    pressed = loop.last_pressed
    clutch = " ".join(
        f"{s}={'n/a' if pressed is None else 'PRESSED' if pressed[s] else 'released'}"
        for s in SIDES)
    active = "+".join(s for s in SIDES if s in loop.lifecycle.active) or "None"
    for side in SIDES:
        obs = observations.get(side)
        st = loop.state[side]
        p = loop.last_proposed.get(side)
        displacement = "n/a" if p is None else f"{np.linalg.norm(p-st.home):.3f} mm"
        tracking = "n/a" if obs is None else f"{obs.health.tracking_error_deg:.3f} deg"
        age = "n/a" if obs is None else f"{(receipt-obs.received)*1000:.1f} ms"
        gate = ("n/a" if p is None and loop.last_gate in ("ACCEPTED (planner only)", "ACCEPTED (geometry checked)", "SUBMITTED (joint-box and geometry checked)")
                else loop.last_gate)
        selection = "selected" if side in loop.selected else "monitor-only"
        if side not in loop.selected and not loop.lifecycle.fault:
            gate = "MONITOR_ONLY"
        physical = loop.lifecycle.physical
        physical_status = ("ENABLED (SDK submissions)" if physical else "DISABLED (recording only)")
        clearance = loop.clearance_status
        if physical:
            clearance += " | LAB JOINT BOX"
        backend = loop.lifecycle.backends.get(side)
        count = backend.counts["send"] if backend else 0
        gap = loop.last_gap.get(side)
        gap_text = "n/a" if gap is None else f"{gap*1000:.2f} ms"
        # Compare controller-reported and proposed in the same base frame.
        yield (f"[DIAG] arm={active} side={side} mode={loop.arm} selection={selection} clutch: {clutch} | "
               f"measured_tcp={array(None if obs is None else obs.tcp[:3])} "
               f"proposed_tcp={array(p)} | displacement_from_start={displacement} | "
               f"tracking={tracking} | gate={gate} | clearance={clearance} | "
               f"transmission={physical_status} | telemetry_age={age} "
               f"cycle={cycle_ms:.2f} ms | send_gap={gap_text} | "
               f"late_cycles={loop.late_cycles} | records={count}")


class DiagnosticOutput:
    """Bounded, nonblocking queue; terminal IO never runs in the planner."""
    def __init__(self):
        self.queue = queue.Queue(maxsize=64)
        self.dropped = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set() or not self.queue.empty():
            try:
                message = self.queue.get(timeout=.05)
            except queue.Empty:
                continue
            print(message, flush=True)

    def offer(self, message):
        try:
            self.queue.put_nowait(message)
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)


def stream_events(before, loop):
    after = loop.lifecycle.active
    transport = "physical" if loop.lifecycle.physical else "recording only"
    for side in SIDES:
        if side in after and side not in before:
            yield f"{side.upper()} CARTESIAN STREAM START ({transport})"
        if side in before and side not in after:
            yield f"{side.upper()} HOLD ({transport}; stop requested)"


def live(profile, debug_hz=5.0, leader_port="/dev/rby1_leader_arm", *,
         arm="both", physical=False, workspace="rectangular",
         check_clearance=False):

    selected_sides(arm)

    if physical:
        print(
            f"REQUESTED PHYSICAL RUN | "
            f"Taeuk settings + MuJoCo | {arm}"
        )

    settings, models, watch, limits, ws, hand, idle, pair, leader, clearance = load_live(
        profile,
        leader_port,
        physical=physical,
        workspace=workspace,
        check_clearance=check_clearance,
    )
    print_profile(profile, limits, physical=physical, workspace=workspace, clearance=clearance is not None, settings=settings)
    print(f"Arm selection: {arm.upper()} | both followers monitored")
    loop = None
    lifecycle = None
    output = None
    worst = 0.
    try:
        print(f"Opening RB-Y1 leader: {leader_port}", flush=True)
        leader.open()
        leader.start()
        first = leader.wait_first_frame(timeout_s=5.0)
        print(f"RB-Y1 connected: frame {first.seq}", flush=True)
        pair.start()
        startup = pair.latest(wait=True)
        # Complete read-only preflight before opening selected command channels.
        loop = DirectLoop(settings, models, watch, limits, startup,
                          ws, hand, idle, profile=profile, arm=arm, workspace=workspace, clearance=clearance)
        if physical:
            from dasl_rb5_sim._teleop.rb5 import RB5
            from dasl_rb5_sim.hardware.tcp_config import ARM_IPS
            # Enforce both controller and planner limits without changing pendant settings.
            pressed = loop._check_frame(leader.latest())
            if any(pressed.values()):
                raise RuntimeError("release both clutches before arming")
            clearance.validate(startup, {})
            if any(startup[s].robot_state != 1 for s in SIDES):
                raise RuntimeError("both followers must be idle before arming")
            print("Read-only arming preflight:")
            for side in SIDES:
                print(f"  {side.upper()} joints={np.round(startup[side].q,3)} "
                      f"FK residual={np.linalg.norm(loop.state[side].bias):.2f} mm")
            if input("Confirm selected arms, startup poses, clear workspace and physical stop readiness. Type ARM: ") != "ARM":
                print("Cancelled; no hardware commands sent.")
                return
            refreshed = pair.latest()
            for side in SIDES:
                check_observation(side, refreshed[side], time.monotonic())
                if refreshed[side].robot_state != 1 or np.max(np.abs(refreshed[side].q-startup[side].q)) > .05:
                    raise RuntimeError(f"{side}: pose/state changed during operator confirmation")
            clearance.validate(refreshed, {})
            if any(loop._check_frame(leader.latest()).values()):
                raise RuntimeError("release both clutches before arming")
            backends = {s: PhysicalBackend(RB5(ARM_IPS[s], settings.servo), s)
                        for s in selected_sides(arm)}
            current = pair.latest()
            for side in SIDES:
                check_observation(side, current[side], time.monotonic())
                if np.max(np.abs(current[side].q-startup[side].q)) > .05:
                    raise RuntimeError(f"{side}: pose changed during preflight")
            lifecycle = PhysicalLifecycle(
                arm,
                backends,
                clearance=clearance,
                joint_limits=settings.safety.joint_limit_deg,
            )
            loop = DirectLoop(settings, models, watch, limits, current,
                              ws, hand, idle, profile=profile, arm=arm, lifecycle=lifecycle,
                              workspace=workspace, clearance=clearance)
            if any(loop._check_frame(leader.latest()).values()):
                raise RuntimeError("clutch pressed during arming")
        print("===== DASL DIRECT PHYSICAL CARTESIAN TELEOP =====")
        print("Planner: Taeuk | transport: " + ("RB5 physical; Taeuk limits and MuJoCo geometry gates"
              if physical else "recording only | physical transmission DISABLED"))
        print("Automatic ready-pose movement: DISABLED")
        for side in SIDES:
            st = loop.state[side]
            print(f"{side.upper()} measured joints: {np.round(startup[side].q, 3)}")
            print(f"  TCP offset (configured): {models[side].offset}")
            print(f"  FK residual: {np.linalg.norm(st.bias):.2f} mm")
        if arm == "both":
            print("Release both clutches, then operate either or both. Ctrl+C exits.", flush=True)
        else:
            print(f"Release both clutches, then use only the {arm.upper()} clutch. "
                  "Unselected clutch triggers a latched fault. Ctrl+C exits.", flush=True)
        output = DiagnosticOutput()
        next_tick = time.monotonic()
        next_status = next_tick
        while True:
            started = time.monotonic()
            before = loop.lifecycle.active.copy()
            observations = {}
            try:
                frame = leader.latest()
                observations = pair.latest()
                loop.cycle(frame, observations, leader.latest,
                           latest_observations=pair.latest, cycle_started=started)
            except BaseException as exc:
                # Acquisition can fail before cycle() is entered.
                if loop.lifecycle.fault is None:
                    loop.last_gate = f"REJECTED: {exc}"
                    loop.last_proposed = {}
                    loop.last_pressed = None
                    loop.clearance_status = "NOT EVALUATED"
                    loop.rejected_cycles += 1
                    loop.lifecycle.trip(exc)
                if not isinstance(exc, KeyboardInterrupt):
                    now = time.monotonic()
                    for line in diagnostic_lines(loop, observations, now,
                                                 (now-started)*1000):
                        output.offer(line)
                    output.offer(f"[DIAG] FAULT: {exc}")
                raise
            now = time.monotonic()
            elapsed = (now-started)*1000
            worst = max(worst, elapsed)
            for event in stream_events(before, loop):
                output.offer(event)
            if now >= next_status:
                for line in diagnostic_lines(loop, observations, now, elapsed):
                    output.offer(line)
                next_status = now + 1.0/debug_hz
            # Never catch up missed cycles with a burst of records.
            next_tick = max(next_tick + PERIOD, now)
            time.sleep(max(0., next_tick - time.monotonic()))
    except KeyboardInterrupt:
        print("Operator stopped.", flush=True)
    finally:
        original_error = sys.exc_info()[1]
        cleanup_errors = []
        if lifecycle is not None:
            try:
                lifecycle.shutdown(pair.latest)
                print("[DIAG] Selected physical stops acknowledged; fresh idle verified.", flush=True)
            except BaseException as exc:
                cleanup_errors.append(str(exc))
                print(f"[DIAG] {exc}", file=sys.stderr, flush=True)
                if original_error is not None:
                    original_error.add_note(str(exc))
        for name, resource in (("loop", None if lifecycle is not None else loop), ("leader", leader), ("telemetry", pair),
                               ("diagnostics", output)):
            if resource is None:
                continue
            try:
                result = resource.close()
                if result is False:
                    raise RuntimeError("close did not complete")
            except Exception as exc:
                message = f"{name} cleanup: {exc}"
                cleanup_errors.append(message)
                print(f"[DIAG] {message}", file=sys.stderr, flush=True)
                if original_error is not None:
                    original_error.add_note(message)
        submitted = sum(b.counts["send"] for b in lifecycle.backends.values()) if lifecycle else 0
        if loop is not None:
            print(f"[DIAG] SHUTDOWN SUMMARY: approved={loop.commands} "
                  f"rejected_cycles={loop.rejected_cycles} transmitted={submitted} "
                  f"cycle_max={worst:.2f} ms dropped_status_lines={output.dropped if output else 0}",
                  flush=True)
        print(f"Physical servo submissions reported successful: {submitted}", flush=True)
        if cleanup_errors and original_error is None:
            raise RuntimeError("; ".join(cleanup_errors))


# Offline integration fixtures. Actual RB5Model, Watch, Limits, and
# plan_candidate are imported; only input, workspace and transport are doubles.
class Regression(unittest.TestCase):
    def setUp(self):
        self.setup_profile(OperatingProfile())

    def setup_profile(self, profile, settings_template=None, direction="x", *, arm="both", workspace="commissioning"):
        from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
        from dasl_rb5_sim._teleop.safety import Watch
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06
        self.now = 10.
        self.seq = 0
        self.models = {s: RB5Model(verified_offset(s)) for s in SIDES}
        # Recorded starting joints, with synthetic matching CB06 packets.
        q = {"left": [197.32, -63.52, -79.95, 52.77, -31.8, 247.95],
             "right": [153.62, 65.97, 81.43, -66.68, 154.57, 1.5]}
        self.obs = {}
        for s in SIDES:
            j = np.asarray(q[s])
            p, r = self.models[s].tcp(j)
            d = SimpleNamespace(jnt_ang=j, jnt_ref=j, real_vs_simulation_mode=0,
                init_state_info=6, is_freedrive_mode=0, collision_detect_onoff=1,
                op_stat_collision_occur=0, op_stat_self_collision=0, op_stat_sos_flag=0,
                op_stat_ems_flag=0, op_stat_soft_estop_occur=0, default_speed=.1, robot_state=1)
            self.obs[s] = Observation(j, np.r_[p, zyx_from_rot(r)], self.now, assess_cb06(d, active=False))
        # Fixture only, not a replacement for the real configuration.
        cfg = SimpleNamespace(servo=SimpleNamespace(period_s=PERIOD),
            mapping=SimpleNamespace(speed_mm_s=100., speed_tangential_mm_s=100.,
                accel_mm_s2=250., lead_per_step=5., max_lag_mm=10.),
            yaw=SimpleNamespace(speed_deg_s=15., range_deg=90., max_lag_deg=5.),
            safety=SimpleNamespace(joint_speed_deg_per_cycle=[1.5]*6, joint_limit_deg=[360.]*6,
                max_gap_s=.03, max_late_cycles=3,
                j5_slow_deg=20., j5_stop_deg=10., shoulder_slow_mm=50.,
                shoulder_stop_mm=20., elbow_slow_deg=20., elbow_stop_deg=10.,
                joint_limit_slow_deg=15., joint_limit_stop_deg=10., min_speed_scale=.1))
        if settings_template is not None:
            cfg = deepcopy(settings_template)
        lim = configured_limits(cfg, profile)
        class Range:
            def __init__(self, p): self.p = p.copy()
            def clamp(self, p):
                d = p - self.p
                n = np.linalg.norm(d)
                return self.p + d * min(1., profile.travel_mm / max(n, 1e-12))
        class Hand:
            # Synthetic leader Cartesian displacement in mm; upstream clutch.
            def __init__(self, p, sign):
                from dasl_rb5_sim._teleop.leader import Clutch
                self.clutch = Clutch()
                self.p, self.sign, self.origin = p, sign, None
                if direction == "vertical":
                    self.direction = np.array([0.,0.,1.])
                elif direction == "tangential":
                    r = np.hypot(p[0],p[1])
                    if r <= 1e-9: raise ValueError("undefined tangent at base origin")
                    self.direction = np.array([-p[1],p[0],0.])/r
                else:
                    self.direction = None
            def update(self, angle, raw):
                _, event = self.clutch.update(raw)
                if event == "engaged": self.origin = angle.copy()
                if self.origin is None: return self.p.copy()
                delta = self.sign * (angle[:3] - self.origin[:3]) * 10.
                return self.p + (delta if self.direction is None else self.direction*delta[0])
        rotations = {
            "left": np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),
            "right": np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])}
        factory = workspace_factory(rotations, profile, workspace) if workspace == "rectangular" else lambda s,p: Range(p)
        self.loop = DirectLoop(cfg, self.models, Watch(cfg.safety), lim, self.obs,
            factory, lambda s,p: Hand(p, 1 if s == "left" else -1),
            lambda *a: None, profile=profile, arm=arm, clock=lambda: self.now, workspace=workspace)

    def frame(self, l=False, r=False, movement=0.):
        self.seq += 1
        a = np.zeros((2,7))
        a[:,0] = movement
        return SimpleNamespace(q=a, raw_left=256*int(l), raw_right=256*int(r),
            clutch_left=l, clutch_right=r, seq=self.seq, t_mono=self.now)

    def step(self, l=False, r=False, movement=0., **kw):
        self.loop.cycle(self.frame(l,r,movement), self.obs, **kw)

    def activate(self, l=True, r=True):
        self.step()
        self.step(l,r)
        self.step(l,r)
        self.step(l,r,.1)

    def test_dual_plan_and_independent_release(self):
        self.activate()
        self.assertEqual(self.loop.lifecycle.active, set(SIDES))
        for s in SIDES:
            st = self.loop.state[s]
            self.assertGreater(np.linalg.norm(st.target-st.home), 0.)
            self.assertLessEqual(np.linalg.norm(st.target-st.home), .04000001)
        self.step(False, True, .2)
        self.assertEqual(self.loop.lifecycle.active, {"right"})
        self.assertEqual(self.loop.lifecycle.backends["left"].counts["end"], 1)
        self.step()
        self.assertFalse(self.loop.lifecycle.active)
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["end"], 1)

    def test_arm_flag_precedence(self):
        self.assertEqual(arm_from_args(SimpleNamespace(), {}), "both")
        self.assertEqual(arm_from_args(SimpleNamespace(), {"DASL_ARM":"right"}), "right")
        self.assertEqual(arm_from_args(SimpleNamespace(arm="left"), {"DASL_ARM":"right"}), "left")
        with self.assertRaises(ValueError):
            arm_from_args(SimpleNamespace(), {"DASL_ARM":"invalid"})

    def test_single_arm_modes(self):
        for arm in SIDES:
            with self.subTest(arm=arm):
                self.setup_profile(OperatingProfile(), arm=arm)
                peer = next(s for s in SIDES if s != arm)
                self.activate(arm == "left", arm == "right")
                self.assertEqual(self.loop.lifecycle.active, {arm})
                self.assertEqual(set(self.loop.last_proposed), {arm})
                self.assertGreater(np.linalg.norm(self.loop.state[arm].previous), 0.)
                self.assertIsNone(self.loop.state[peer].hand)
                self.assertEqual(self.loop.lifecycle.backends[peer].counts,
                                 dict(begin=0, send=0, end=0, stop=0))
                lines = dict(zip(SIDES, diagnostic_lines(self.loop, self.obs, self.now, 3.)))
                self.assertIn(f"mode={arm}", lines[arm])
                self.assertIn("selection=selected", lines[arm])
                self.assertIn("selection=monitor-only", lines[peer])
                self.assertIn("gate=MONITOR_ONLY", lines[peer])
                self.assertIn("proposed_tcp=n/a", lines[peer])
                self.step()
                self.assertEqual(self.loop.lifecycle.backends[arm].counts["end"], 1)
                self.assertFalse(self.loop.lifecycle.active)

    def test_unselected_clutch_fault(self):
        for arm in SIDES:
            for already_active in (False, True):
                with self.subTest(arm=arm, already_active=already_active):
                    self.setup_profile(OperatingProfile(), arm=arm)
                    if already_active:
                        self.activate(arm == "left", arm == "right")
                    n = self.loop.commands
                    with self.assertRaisesRegex(RuntimeError, "not enabled"):
                        self.step(True, True, .2)
                    self.assertEqual(self.loop.commands, n)
                    self.assertTrue(self.loop.lifecycle.fault)
                    self.assertTrue(all(b.counts["stop"] == 1
                                        for b in self.loop.lifecycle.backends.values()))

    def test_unselected_clutch_late_change_fault(self):
        for arm in SIDES:
            self.setup_profile(OperatingProfile(), arm=arm)
            self.activate(arm == "left", arm == "right")
            n = self.loop.commands
            with self.assertRaisesRegex(RuntimeError, "not enabled"):
                self.step(arm == "left", arm == "right", .2,
                          latest=lambda: self.frame(True, True, .2))
            self.assertEqual(self.loop.commands, n)

    def test_monitored_peer_fault_stops_selected_arm(self):
        for arm in SIDES:
            self.setup_profile(OperatingProfile(), arm=arm)
            self.activate(arm == "left", arm == "right")
            peer = next(s for s in SIDES if s != arm)
            n = self.loop.commands
            self.obs[peer] = replace(self.obs[peer], received=self.now-MAX_AGE-.001)
            with self.assertRaisesRegex(RuntimeError, f"{peer}: stale"):
                self.step(arm == "left", arm == "right", .2)
            self.assertEqual(self.loop.commands, n)
            self.assertTrue(all(b.counts["stop"] == 1
                                for b in self.loop.lifecycle.backends.values()))

    def test_recording_lifecycle_rejects_unselected_arm(self):
        for arm in SIDES:
            lifecycle = CoordinatedStop(arm=arm)
            peer = next(s for s in SIDES if s != arm)
            with self.assertRaisesRegex(RuntimeError, "not selected"):
                lifecycle.begin(peer)
            with self.assertRaisesRegex(RuntimeError, "not selected"):
                lifecycle.send(peer, np.zeros(3), np.zeros(3))
            self.assertEqual(lifecycle.backends[peer].counts["begin"], 0)
            self.assertEqual(lifecycle.backends[peer].counts["send"], 0)

    def physical_fixture(self, arm, profile=None, settings=None):
        """Synthetic-only commissioning fixture; no real controller or file."""
        profile = profile or OperatingProfile()
        self.setup_profile(profile, settings, arm=arm)
        # Test-only envelope around synthetic measured joints. NEVER exported.
        spec = {
            "schema": 1, "approval_id": "MOCK TEST ONLY",
            "arms": {s: {"ip": ip, "q_min_deg": (self.obs[s].q-30).tolist(),
                        "q_max_deg": (self.obs[s].q+30).tolist()}
                     for s,ip in (("left","10.0.2.6"),("right","10.0.2.7"))},
            "modes": {arm: dict(radial_mm_s=250., tangential_mm_s=360.,
                        accel_mm_s2=2500., joint_speed_deg_s=[75,60,60,60,60,60],
                        lead_mm=14.4, travel_mm=25., joint_travel_deg=20.,
                        speed_bar_max=.1)}
        }
        class MockPhysical:
            def __init__(self):
                self.counts = dict(begin=0, send=0, stop=0)
                self.stop_event = threading.Event()
                self.fail = False
            def begin_streaming(self):
                self.counts["begin"] += 1
            def send_servo(self, xyz, rpy):
                if self.fail:
                    raise RuntimeError("mock submission failure")
                self.counts["send"] += 1
            def check_errors(self):
                pass
            def request_stop(self):
                self.counts["stop"] += 1
                self.stop_event.set()
        self.obs = {s: replace(o, q_ref=o.q.copy(), tcp_ref=o.tcp.copy())
                    for s,o in self.obs.items()}
        self.envelope_data = spec
        self.mock_backends = {s:MockPhysical() for s in selected_sides(arm)}
        self.loop.lifecycle = PhysicalLifecycle(arm, self.mock_backends,
                        CommissionedEnvelope(spec, arm, profile), clock=lambda: self.now)
        # Mock clearance explicitly; the real scene is not bundled with tests.
        self.mock_clearance_calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: self.mock_clearance_calls.append(tuple(inc)))
        return self.loop.lifecycle

    def physical_step(self, left=False, right=False, movement=0.):
        frame = self.frame(left,right,movement)
        self.loop.cycle(frame, self.obs, latest=lambda:frame, latest_observations=lambda:self.obs)

    def activate_physical(self, arm):
        clutches = tuple(s in selected_sides(arm) for s in SIDES)
        self.physical_step()
        self.physical_step(*clutches)
        self.physical_step(*clutches)
        self.physical_step(*clutches,.1)

    def test_physical_modes_and_profiles_mocked(self):
        for arm in ("left","right","both"):
            for reference in (False, True):
                with self.subTest(arm=arm, reference=reference):
                    cfg = reference_fixture_settings() if reference else None
                    profile = reference_profile(cfg,SimpleNamespace()) if reference else OperatingProfile()
                    lc = self.physical_fixture(arm,profile,cfg)
                    self.activate_physical(arm)
                    self.assertEqual(lc.active,set(selected_sides(arm)))
                    self.assertEqual(self.loop.commands,len(selected_sides(arm)))
                    self.assertEqual(set(self.mock_backends),set(selected_sides(arm)))
                    lc.trip("test end")
                    for b in self.mock_backends.values():
                        self.assertTrue(b.stop_event.wait(1.))

    def test_physical_envelope_rejects_unapproved_profile_and_peer(self):
        lc = self.physical_fixture("left")
        bad = deepcopy(self.envelope_data)
        bad["modes"]["left"]["radial_mm_s"] = 19.
        with self.assertRaisesRegex(ValueError,"ceiling"):
            CommissionedEnvelope(bad,"left",OperatingProfile())
        with self.assertRaisesRegex(ValueError,"does not authorize"):
            CommissionedEnvelope(self.envelope_data,"both",OperatingProfile())
        self.activate_physical("left")
        n = self.loop.commands
        self.obs["right"] = replace(self.obs["right"],q_ref=self.obs["right"].q+31)
        with self.assertRaisesRegex(RuntimeError,"right: outside commissioned"):
            self.physical_step(True,False,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))
        self.assertTrue(lc.fault)

    def test_physical_release_independent_and_idle_verification(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.physical_step(False,True,.2)
        self.assertEqual(lc.active,{"right"})
        st = lc.stopping["left"]
        ack = st.future.result(timeout=1.)
        self.assertEqual(self.mock_backends["right"].counts["stop"],0)
        # Stop acknowledgement is not idle confirmation.
        lc.observe(self.obs)
        self.assertIn("left", lc.stopping)
        for dt in (.005,.01):
            self.now = ack+dt
            self.obs = {s:replace(o,received=self.now) for s,o in self.obs.items()}
            lc.observe(self.obs)
            if dt == .005:
                lc.observe(self.obs)  # Cannot count same packet twice.
                self.assertIn("left",lc.stopping)
        self.assertNotIn("left",lc.stopping)
        self.physical_step(False,True,.3)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_physical_moving_unselected_fault(self):
        lc = self.physical_fixture("right")
        self.activate_physical("right")
        n = self.loop.commands
        self.obs["left"] = replace(self.obs["left"],robot_state=3)
        with self.assertRaisesRegex(RuntimeError,"left: unexpected robot state"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_physical_submission_failure_stops_selected_pair(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.mock_backends["left"].fail=True
        n = self.mock_backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError,"submission failure"):
            self.physical_step(True,True,.2)
        self.assertEqual(self.mock_backends["right"].counts["send"],n)
        self.assertTrue(lc.fault)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))

    def test_physical_no_deadline_bypass_or_missing_clutch_reread(self):
        for disabled in (False,True):
            lc = self.physical_fixture("left")
            with self.assertRaisesRegex(RuntimeError,"physical deadline|fresh clutch"):
                self.loop.cycle(self.frame(),self.obs,enforce_deadline=not disabled)
            self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))
            self.assertEqual(self.loop.commands,0)

    def test_physical_changed_feedback_blocks_dispatch(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        frame = self.frame(True,True,.2)
        current = dict(self.obs)
        current["right"] = replace(current["right"],q=current["right"].q+.06)
        with self.assertRaisesRegex(RuntimeError,"measured joints changed"):
            self.loop.cycle(frame,self.obs,latest=lambda:frame,
                            latest_observations=lambda:current)
        self.assertEqual(self.loop.commands,n)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))

    def moving_samples(self, arm, changed_side, delta=.06):
        """Advancing controller-reference and encoder packets, with real FK."""
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        lc = self.physical_fixture(arm, profile, cfg)
        self.activate_physical(arm)
        old = {s: replace(o, received=self.now-.006) for s,o in self.obs.items()}
        fresh = dict(self.obs)
        o = fresh[changed_side]
        q = o.q.copy()
        q[0] += delta
        # Measured joints lag the reference slightly, within the unchanged
        # health limit; actual and reference TCP are independently derived.
        q_ref = q.copy()
        q_ref[0] += .01
        p, r = self.models[changed_side].tcp(q)
        pr, rr = self.models[changed_side].tcp(q_ref)
        active = changed_side in lc.active
        packet = SimpleNamespace(jnt_ang=q, jnt_ref=q_ref,
            real_vs_simulation_mode=0, init_state_info=6, is_freedrive_mode=0,
            collision_detect_onoff=1, op_stat_collision_occur=0,
            op_stat_self_collision=0, op_stat_sos_flag=0, op_stat_ems_flag=0,
            op_stat_soft_estop_occur=0, default_speed=.1,
            robot_state=3 if active else 1)
        fresh[changed_side] = replace(o, q=q, q_ref=q_ref,
            tcp=np.r_[p,zyx_from_rot(r)], tcp_ref=np.r_[pr,zyx_from_rot(rr)],
            health=assess_cb06(packet, active=active), robot_state=packet.robot_state)
        frame = self.frame("left" in lc.active, "right" in lc.active, .2)
        return lc, old, fresh, frame

    def test_reference_planner_separate_from_measured_clearance(self):
        from unittest.mock import patch
        from dasl_rb5_sim.control.dual_cycle import plan_candidate
        lc, old, fresh, frame = self.moving_samples("right", "right")
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate", wraps=plan_candidate) as planner:
            self.loop.cycle(frame, fresh, latest=lambda:frame, latest_observations=lambda:fresh)
            args = planner.call_args.args
            np.testing.assert_array_equal(args[2], fresh["right"].tcp_ref[:3])
            np.testing.assert_array_equal(args[3], fresh["right"].q_ref)
        self.assertIs(calls[-1][0],fresh)
        target = self.loop.state["right"].target
        o = fresh["right"]
        dq = self.models["right"].predict(o.q_ref, target-o.tcp_ref[:3], dyaw_deg=0.)
        np.testing.assert_allclose(calls[-1][1]["right"], o.q_ref+dq-o.q, atol=1e-10)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_advancing_feedback_revalidated_for_all_arm_modes(self):
        for arm,side in (("left","left"),("right","right"),("both","right")):
            with self.subTest(arm=arm):
                lc,old,fresh,frame = self.moving_samples(arm,side)
                calls = []
                self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
                n = self.loop.commands
                self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
                self.assertEqual(self.loop.commands-n,len(selected_sides(arm)))
                self.assertIs(calls[-1][0],fresh)
                self.assertEqual(set(calls[-1][1]),set(selected_sides(arm)))
                self.assertIsNone(lc.fault)
                lc.trip("test end")
                self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_dual_refresh_after_first_submission(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        readings = iter((old,fresh))
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:next(readings))
        self.assertEqual(self.loop.commands-n,2)
        self.assertIs(calls[-1][0],fresh)
        self.assertEqual(set(calls[-1][1]),set(SIDES))
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_envelope_free_reference_feedback(self):
        _,old,fresh,frame = self.moving_samples("right","right")
        ids = {"left":np.arange(6),"right":np.arange(6,12)}
        model = SimpleNamespace(jnt_range=np.tile([-np.pi,np.pi],(12,1)))
        calls = []
        clearance = SimpleNamespace(bridge=SimpleNamespace(joint_ids=ids),
            scene=SimpleNamespace(model=model), convert=lambda q: np.deg2rad((q+180)%360-180),
            validate=lambda obs, inc: calls.append((obs,inc)))
        lc = PhysicalLifecycle("right",self.mock_backends,clock=lambda:self.now,
            clearance=clearance,joint_limits=self.loop.settings.safety.joint_limit_deg)
        lc.active.add("right")  # Existing stream, entirely mocked.
        self.loop.lifecycle = lc
        self.loop.clearance = clearance
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands-n,1)
        self.assertIsNone(lc.envelope)
        self.assertIs(calls[-1][0],fresh)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_stationary_peer_drift_still_blocks_dispatch(self):
        lc,old,fresh,frame = self.moving_samples("left","right")
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"stationary joints changed"):
            self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))

    def test_fresh_sweep_rejection_stops_before_send(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        def validate(obs,inc):
            if obs is fresh:
                raise RuntimeError("refreshed clearance rejection")
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"refreshed clearance rejection"):
            self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_missing_reference_tcp_rejected(self):
        lc,old,fresh,frame = self.moving_samples("right","right")
        fresh["right"] = replace(fresh["right"],tcp_ref=None)
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"missing controller reference"):
            self.loop.cycle(frame, old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_revalidation_can_exceed_nominal_period_within_send_gap(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        def validate(obs,inc):
            if obs is fresh:
                self.now += PERIOD+.001
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda: SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,0)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def advance_feedback_clock(self, dt):
        self.now += dt
        self.obs = {side: replace(obs, received=self.now) for side,obs in self.obs.items()}

    def test_taeuk_gap_accepts_24ms_and_late_recovery_resets(self):
        lc = self.physical_fixture("right")
        self.activate_physical("right")
        self.advance_feedback_clock(.024)
        self.physical_step(False,True,.2)
        self.assertAlmostEqual(self.loop.last_gap["right"],.024)
        self.assertEqual(self.loop.late_cycles,0)
        held = self.loop.state["right"].target.copy()
        self.advance_feedback_clock(.031)
        self.physical_step(False,True,.4)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertIn("HOLD (late send gap",self.loop.last_gate)
        np.testing.assert_array_equal(self.loop.state["right"].target,held)
        np.testing.assert_array_equal(self.loop.state["right"].previous,np.zeros(3))
        self.advance_feedback_clock(.020)
        self.physical_step(False,True,.5)
        self.assertEqual(self.loop.late_cycles,0)
        self.assertFalse(np.array_equal(self.loop.state["right"].target,held))
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_taeuk_late_streak_freezes_both_then_stops(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        n = self.loop.commands
        for i in range(2):
            self.advance_feedback_clock(.031)
            self.physical_step(True,True,.3+i*.1)
            self.assertEqual(self.loop.commands,n+2*(i+1))
            self.assertEqual(self.loop.late_cycles,i+1)
            for s in SIDES:
                np.testing.assert_array_equal(self.loop.state[s].target,held[s])
        self.advance_feedback_clock(.031)
        with self.assertRaisesRegex(RuntimeError,"3 consecutive late send-gap cycles"):
            self.physical_step(True,True,.6)
        self.assertEqual(self.loop.commands,n+4)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_hold_must_pass_clearance(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.031)
        n = self.loop.commands
        def blocked(obs,inc):
            self.assertEqual(set(inc),set(SIDES))
            raise RuntimeError("late hold collision")
        self.loop.clearance = SimpleNamespace(validate=blocked)
        with self.assertRaisesRegex(RuntimeError,"late hold collision"):
            self.physical_step(True,True,.3)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_after_first_refresh_freezes_before_submission(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        calls = []
        def validate(obs,inc):
            calls.append(obs)
            if obs is fresh and sum(o is fresh for o in calls)==1:
                self.now += .031
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertGreaterEqual(sum(o is fresh for o in calls),2)
        for side in SIDES:
            np.testing.assert_array_equal(self.loop.state[side].target,held[side])
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def partial_late_fixture(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.025)
        snapshot = dict(self.obs)
        calls = 0

        def latest_observations():
            nonlocal calls
            calls += 1
            if calls == 2:
                self.advance_feedback_clock(.006)
                return self.obs
            return snapshot

        frame = self.frame(True,True,.2)
        return lc, snapshot, frame, latest_observations

    def test_partial_dispatch_late_freezes_unsent_and_revalidates(self):
        lc,snapshot,frame,latest_observations = self.partial_late_fixture()
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs,inc:calls.append((obs,inc)))
        n = self.loop.commands
        self.loop.cycle(frame,snapshot,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=latest_observations)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertFalse(np.array_equal(self.loop.state["left"].target,held["left"]))
        np.testing.assert_array_equal(self.loop.state["right"].target,held["right"])
        self.assertEqual(set(calls[-1][1]),set(SIDES))
        self.assertIs(calls[-1][0],self.obs)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_partial_late_hold_clearance_failure_stops_pair(self):
        lc,snapshot,frame,latest_observations = self.partial_late_fixture()
        n = self.loop.commands
        def validate(obs,inc):
            if obs is self.obs:
                raise RuntimeError("mixed pair late hold collision")
        self.loop.clearance = SimpleNamespace(validate=validate)
        with self.assertRaisesRegex(RuntimeError,"mixed pair late hold collision"):
            self.loop.cycle(frame,snapshot,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                            latest_observations=latest_observations)
        self.assertEqual(self.loop.commands,n+1)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_policy_reads_fixture_settings(self):
        cfg = reference_fixture_settings()
        cfg.safety.max_gap_s = .027
        cfg.safety.max_late_cycles = 2
        lc = self.physical_fixture("left", reference_profile(cfg,SimpleNamespace()),cfg)
        self.activate_physical("left")
        self.advance_feedback_clock(.028)
        self.physical_step(True,False,.3)
        self.assertEqual(self.loop.late_cycles,1)
        self.advance_feedback_clock(.028)
        with self.assertRaisesRegex(RuntimeError,"2 consecutive late send-gap cycles"):
            self.physical_step(True,False,.4)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))

    def test_clutch_release_during_fresh_sweep_blocks_send(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        released = self.frame(False,True,.2)
        frames = iter((frame,frame,released))
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"clutch changed during physical revalidation"):
            self.loop.cycle(frame,old,latest=lambda:next(frames),latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_fk_cache_exact_upstream_equivalence(self):
        # Distinct inputs, both models and all upstream FK consumers.
        for side in SIDES:
            model = self.models[side]
            cached = cycle_fk_model(model)
            for shift in (0., .001, .06, -.02):
                q = self.obs[side].q.copy()
                q[0] += shift
                np.testing.assert_array_equal(cached.flange(q), model.flange(q))
                self.assertEqual(cached.shoulder_margin(q), model.shoulder_margin(q))
                for a,b in zip(cached.tcp(q),model.tcp(q)):
                    np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(cached.jacobian(q),model.jacobian(q))
                np.testing.assert_array_equal(cached.predict(q, [1.,0.,0.]),
                                              model.predict(q, [1.,0.,0.]))

    def test_fk_cache_reuses_only_exact_pose_and_is_isolated(self):
        from unittest.mock import patch
        model = self.models["left"]
        q = self.obs["left"].q.copy()
        with patch.object(model, "flange", wraps=model.flange) as fk:
            cached = cycle_fk_model(model)
            cached.shoulder_margin(q)
            cached.tcp(q)
            first = cached.flange(q)
            first[:] = 0.  # Returned arrays cannot corrupt the cache.
            self.assertEqual(fk.call_count,1)
            self.assertFalse(np.all(cached.flange(q)==0.))
            q[0] += .000001
            cached.tcp(q)
            self.assertEqual(fk.call_count,2)
            cycle_fk_model(model).tcp(q)
            self.assertEqual(fk.call_count,3)

    def test_dh_cache_reuses_unchanged_joint_transforms(self):
        from unittest.mock import patch
        model = self.models["left"]
        q1 = self.obs["left"].q.copy()
        q2 = q1.copy()
        q2[0] += .01
        expected1, expected2 = model.flange(q1), model.flange(q2)
        with patch.object(model, "_dh", wraps=model._dh) as dh:
            cached = cycle_fk_model(model)
            np.testing.assert_array_equal(cached.flange(q1), expected1)
            first = dh.call_count
            self.assertGreater(first, 1)
            np.testing.assert_array_equal(cached.flange(q2), expected2)
            self.assertEqual(dh.call_count, first + 1)
            # New cycle has no previous transform state.
            np.testing.assert_array_equal(cycle_fk_model(model).flange(q2), expected2)
            self.assertEqual(dh.call_count, 2 * first + 1)

    def test_fk_cache_cleared_after_success_and_rejection(self):
        self.activate()
        self.assertIsNone(self.loop._cycle_models)
        self.now += MAX_AGE + .001
        with self.assertRaisesRegex(RuntimeError,"stale"):
            self.step(True,True)
        self.assertIsNone(self.loop._cycle_models)

    def test_physical_sdk_adapter_checked_returns(self):
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        events = []
        result = SimpleNamespace(type=lambda: "success")
        failure = SimpleNamespace(type=lambda: "error")
        robot = SimpleNamespace(
            move_servo_l=lambda *a,**kw: events.append(("servo",kw)) or result,
            task_stop=lambda *a,**kw: events.append(("stop",kw)) or result,
            enable_waiting_ack=lambda *a: events.append(("ack",{})))
        rb5 = SimpleNamespace(rb=SimpleNamespace(ReturnType=SimpleNamespace(Success="success")),
                robot=robot, rc=object(), servo_args=(.02,.1,1.,.5),
                tcp_offset=lambda:(verified_offset("left"),0.),
                begin_streaming=lambda:events.append(("begin",{})),
                check_errors=lambda:None)
        backend = PhysicalBackend(rb5,"left")
        backend.begin_streaming()
        backend.send_servo(np.zeros(3),np.zeros(3))
        backend.request_stop()
        self.assertEqual(backend.counts,dict(begin=1,send=1,end=0,stop=1))
        self.assertEqual(events[-1][0],"stop")
        self.assertEqual(events[-1][1]["timeout"],.5)
        robot.move_servo_l=lambda *a,**kw:failure
        robot.task_stop=lambda *a,**kw:failure
        with self.assertRaisesRegex(RuntimeError,"servo submission"):
            backend.send_servo(np.zeros(3),np.zeros(3))
        with self.assertRaisesRegex(RuntimeError,"task_stop"):
            backend.request_stop()

    def test_physical_failed_stop_still_requests_peer(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        def fail():
            raise RuntimeError("mock stop failure")
        self.mock_backends["left"].request_stop=fail
        lc.trip("fault")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))
        with self.assertRaisesRegex(RuntimeError,"mock stop failure"):
            lc.stopping["left"].future.result(timeout=1.)
        with self.assertRaisesRegex(RuntimeError,"STOP NOT CONFIRMED"):
            lc.observe(self.obs)

    def test_existing_workspace_rejects_reported_tcp(self):
        # An asymmetric restriction stands in for the installed workspace.
        # This uses no synthetic limits in physical mode.
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: np.minimum(p, home+np.array([.01,10.,10.])))
        self.obs["left"] = replace(self.obs["left"],tcp=self.obs["left"].tcp+np.array([.02,0,0,0,0,0]))
        with self.assertRaisesRegex(RuntimeError,"reported TCP outside DASL workspace"):
            self.step()
        self.assertEqual(self.loop.commands,0)

    def test_existing_workspace_rejects_sampled_fk(self):
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: home.copy())
        self.obs["left"] = replace(self.obs["left"], q=self.obs["left"].q+np.array([.001,0,0,0,0,0]))
        with self.assertRaisesRegex(RuntimeError,"sampled FK TCP outside DASL workspace"):
            self.step()
        self.assertEqual(self.loop.commands,0)

    def test_existing_workspace_rejects_planner_target(self):
        from unittest.mock import patch
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: home.copy())
        self.step()
        self.step(True,False)
        self.step(True,False)
        unsafe = SimpleNamespace(reason=None,target=home+np.array([1.,0.,0.]),dq=np.zeros(6))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=unsafe):
            with self.assertRaisesRegex(RuntimeError,"proposed TCP outside DASL workspace"):
                self.step(True,False,.1)
        self.assertEqual(self.loop.commands,0)

    def test_held_start_and_duplicate_frame(self):
        for x in range(4): self.step(True, True, x*.1)
        self.assertEqual(self.loop.commands, 0)
        self.step()
        f = self.frame(True, False)
        for _ in range(4): self.loop.cycle(f, self.obs)
        self.assertEqual(self.loop.commands, 0)

    def test_stale_and_latched_fault(self):
        self.activate()
        n = self.loop.commands
        self.now += .051
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.step(True, True)
        self.assertEqual(self.loop.commands, n)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))
        with self.assertRaisesRegex(RuntimeError, "latched"): self.step()

    def test_send_failure_stops_both(self):
        self.activate()
        self.loop.lifecycle.backends["left"].fail.add("send")
        n = self.loop.lifecycle.backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError, "injected"): self.step(True, True, .15)
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["send"], n)
        self.assertFalse(self.loop.lifecycle.active)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))

    def test_begin_failure_stops_both(self):
        self.loop.lifecycle.backends["right"].fail.add("begin")
        with self.assertRaisesRegex(RuntimeError, "injected"): self.activate(False, True)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))

    def test_stop_failure_still_attempts_peer(self):
        self.activate()
        self.loop.lifecycle.backends["left"].fail.add("stop")
        with self.assertRaisesRegex(RuntimeError, "RECORDED STOP FAILURE"):
            self.loop.close()
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["stop"], 1)
        self.assertTrue(self.loop.lifecycle.fault)

    def test_release_during_planning(self):
        self.activate()
        n = self.loop.commands
        self.step(True, True, .2, latest=lambda: self.frame(False, True, .2))
        self.assertEqual(self.loop.commands, n)
        self.assertEqual(self.loop.lifecycle.active, {"right"})

    def test_fault_on_peer_prevents_both_records(self):
        self.activate()
        n = self.loop.commands
        old = self.obs["right"]
        self.obs["right"] = Observation(old.q, old.tcp, old.received,
            SimpleNamespace(ok=False, tracking_error_deg=0., reasons=("fault",)))
        with self.assertRaisesRegex(RuntimeError, "controller/tracking"):
            self.step(True, True, .2)
        self.assertEqual(self.loop.commands, n)

    def test_clock_deadline(self):
        self.activate()
        n = self.loop.commands
        def later():
            self.now += PERIOD + .001
            return self.frame(True, True, .2)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            self.step(True, True, .2, latest=later)
        self.assertEqual(self.loop.commands, n)

    def test_only_recording_transport(self):
        with self.assertRaises(ValueError):
            CoordinatedStop({"left": object(), "right": object()})
        self.assertFalse(self.loop.lifecycle.physical)


    def test_profile_limits_and_precedence(self):
        args = SimpleNamespace(speed_mm_s=8.)
        pr = profile_from_args(args, {"DASL_SPEED_MM_S":"12", "DASL_ACCEL_MM_S2":"50"})
        self.assertEqual(pr.speed_mm_s, 8.)
        self.assertEqual(pr.accel_mm_s2, 50.)
        self.assertEqual(pr.joint_speed_deg_s, 20.)
        for field, _, cap in PROFILE_FIELDS:
            for bad in (0., -1., float("nan"), float("inf"), cap+1.):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError): replace(pr, **{field:bad})

    def test_tuned_limits_are_applied_to_both_arms(self):
        self.setup_profile(OperatingProfile(speed_mm_s=4., accel_mm_s2=50.,
                                            joint_speed_deg_s=10., lead_mm=1.))
        self.assertAlmostEqual(self.loop.limits.max_step_mm, .08)
        self.assertAlmostEqual(self.loop.limits.max_dstep_mm, .02)
        self.assertLessEqual(max(self.loop.limits.max_dq_deg), .2)
        self.assertLessEqual(self.loop.limits.max_lead_mm, 1.)
        self.activate()
        self.assertEqual(set(self.loop.last_proposed), set(SIDES))
        for side in SIDES:
            st = self.loop.state[side]
            self.assertLessEqual(np.linalg.norm(st.previous), .02000001)

    def test_rectangular_mode_no_hidden_radius(self):
        self.setup_profile(OperatingProfile(), workspace="rectangular")
        for side in SIDES:
            st = self.loop.state[side]
            offset = st.workspace.R.T @ np.array([100., 0., 0.])
            p = st.home + offset
            np.testing.assert_allclose(st.workspace.clamp(p), p, atol=1e-8)
            self.assertGreater(np.linalg.norm(offset), TRAVEL_MM)
            # Inject synthetic FK, so the sampled FK path also crosses the
            # old radius; no physical interpretation of this pose is intended.
            model = self.loop.models[side]
            original_model = model
            class ShiftedModel:
                def tcp(self, q):
                    tcp, r = original_model.tcp(q)
                    return tcp + offset, r
                def __getattr__(self, name):
                    return getattr(original_model, name)
            self.loop.models[side] = ShiftedModel()
            self.loop._check_pose(side, replace(self.obs[side], tcp=np.r_[p, self.obs[side].tcp[3:]]), np.zeros(6))
            self.loop.models[side] = original_model
            outside = st.home + st.workspace.R.T @ np.array([151.,0.,0.])
            with self.assertRaisesRegex(RuntimeError, "outside DASL workspace"):
                self.loop._check_workspace(side, outside, "test target")
            # Verify original vertical boundary for connector-down mounting.
            outside = st.home + st.workspace.R.T @ np.array([0.,0.,51.])
            with self.assertRaisesRegex(RuntimeError, "outside DASL workspace"):
                self.loop._check_workspace(side, outside, "test target")

    def test_workspace_flag_and_legacy_travel(self):
        self.assertEqual(workspace_from_args(SimpleNamespace(), {}), "rectangular")
        self.assertEqual(workspace_from_args(SimpleNamespace(benchmark=True), {}), "commissioning")
        self.assertEqual(workspace_from_args(SimpleNamespace(travel_mm=5.), {}), "commissioning")
        with self.assertRaisesRegex(ValueError, "spherical cap"):
            workspace_from_args(SimpleNamespace(workspace="rectangular", travel_mm=25.), {})

    def test_rectangular_approval_cannot_reuse_spherical_approval(self):
        self.physical_fixture("both")
        with self.assertRaisesRegex(ValueError, "does not authorize the rectangular workspace"):
            CommissionedEnvelope(self.envelope_data, "both", OperatingProfile(), "rectangular")
        spec = deepcopy(self.envelope_data)
        spec["modes"]["both"]["workspace"] = "rectangular"
        del spec["modes"]["both"]["travel_mm"]
        approved = CommissionedEnvelope(spec, "both", OperatingProfile(), "rectangular")
        self.assertEqual(approved.workspace, "rectangular")
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            CommissionedEnvelope(spec, "both", OperatingProfile(), "commissioning")

    def test_physical_requires_clearance(self):
        lc = self.physical_fixture("both")
        self.loop.clearance = None
        with self.assertRaisesRegex(RuntimeError, "requires clearance"):
            self.physical_step()
        self.assertEqual(self.loop.commands, 0)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))
        self.assertIsNotNone(lc.fault)

    def test_clearance_failure_stops_both_before_submission(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.assertIn(("left", "right"), self.mock_clearance_calls)
        count = self.loop.commands
        def reject(observations, increments):
            self.assertEqual(set(increments), set(SIDES))
            raise RuntimeError("Inter-arm clearance: mocked rejection")
        self.loop.clearance = SimpleNamespace(validate=reject)
        with self.assertRaisesRegex(RuntimeError, "Inter-arm clearance"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count)
        self.assertEqual(self.loop.clearance_status, "REJECTED")
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))
        self.assertIsNotNone(lc.fault)

    def test_headless_dispatch_preserves_single_and_dual_sweeps(self):
        self.setup_profile(OperatingProfile())
        guard = HeadlessClearance.__new__(HeadlessClearance)
        guard.convert = lambda q: np.radians(q)
        guard.scene = SimpleNamespace(model=SimpleNamespace(jnt_range=np.tile([-7.,7.],(12,1))),
                                      data=SimpleNamespace(qpos=np.zeros(12)))
        ids = dict(left=np.arange(6), right=np.arange(6,12))
        guard.bridge = SimpleNamespace(joint_ids=ids, qpos_addresses=ids)
        calls = []
        guard.gate = SimpleNamespace(validate=lambda s,d: calls.append(s),
                                     validate_pair=lambda inc: calls.append("pair"))
        guard.validate(self.obs, {})
        self.assertEqual(calls, ["pair"])
        calls.clear()
        guard.validate(self.obs, {"right":np.zeros(6)})
        self.assertEqual(calls, ["right"])
        calls.clear()
        guard.validate(self.obs, {"left":np.zeros(6), "right":np.zeros(6)})
        self.assertEqual(calls, ["left", "right", "pair"])
        np.testing.assert_allclose(guard.scene.data.qpos, np.radians(np.r_[self.obs["left"].q,self.obs["right"].q]))

    def test_tuned_envelope_enforced(self):
        self.setup_profile(OperatingProfile(travel_mm=.01, joint_travel_deg=.01))
        side = "left"
        with self.assertRaisesRegex(RuntimeError, "outside commissioning envelope"):
            self.loop._check_pose(side, self.obs[side], np.array([1.,0,0,0,0,0]))

    def test_diagnostics_truthful_and_per_arm(self):
        self.activate()
        lines = list(diagnostic_lines(self.loop, self.obs, self.now, 6.0))
        self.assertEqual(len(lines), 2)
        for side, line in zip(SIDES, lines):
            for field in (f"side={side}", "left=PRESSED right=PRESSED",
                          "measured_tcp=[", "proposed_tcp=[", "tracking=0.000 deg",
                          "displacement_from_start=", "gate=ACCEPTED (planner only)",
                          "clearance=NOT EVALUATED", "transmission=DISABLED",
                          "telemetry_age=0.0 ms", "cycle=6.00 ms"):
                self.assertIn(field, line)
        self.step(False, True, .15)
        lines = list(diagnostic_lines(self.loop, self.obs, self.now, 1.0))
        self.assertIn("side=left", lines[0])
        self.assertIn("proposed_tcp=n/a", lines[0])
        self.assertIn("gate=n/a", lines[0])
        self.assertIn("gate=ACCEPTED (planner only)", lines[1])
        self.step()
        self.assertTrue(all("proposed_tcp=n/a" in line
                            for line in diagnostic_lines(self.loop, self.obs, self.now, 1.0)))



    def test_physical_debug_retains_fields_and_reports_send_timing(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.024)
        self.physical_step(True,True,.2)
        lines = list(diagnostic_lines(self.loop,self.obs,self.now,24.0))
        self.assertEqual(len(lines),2)
        for side,line in zip(SIDES,lines):
            for field in (f"side={side}", "left=PRESSED right=PRESSED",
                          "measured_tcp=[", "proposed_tcp=[", "tracking=",
                          "displacement_from_start=", "gate=SUBMITTED",
                          "clearance=CHECKED", "transmission=ENABLED",
                          "telemetry_age=", "cycle=24.00 ms", "records=",
                          "send_gap=24.00 ms", "late_cycles=0"):
                self.assertIn(field,line)
        self.advance_feedback_clock(.031)
        self.physical_step(True,True,.4)
        for line in diagnostic_lines(self.loop,self.obs,self.now,31.0):
            self.assertIn("gate=HOLD (late send gap",line)
            self.assertIn("send_gap=31.00 ms",line)
            self.assertIn("late_cycles=1",line)
            self.assertIn("clearance=CHECKED",line)
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.5)
        for line in diagnostic_lines(self.loop,self.obs,self.now,20.0):
            self.assertIn("gate=SUBMITTED",line)
            self.assertIn("send_gap=20.00 ms",line)
            self.assertIn("late_cycles=0",line)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_unopened_serial_cleanup(self):
        calls = []
        bus = SimpleNamespace(port=SimpleNamespace(ser=None), close=lambda: calls.append("closed"))
        guard_unopened_bus(bus)
        bus.close()
        self.assertEqual(calls, [])
        bus.port.ser = object()
        bus.close()
        self.assertEqual(calls, ["closed"])

    def test_unknown_port_cleanup_not_suppressed(self):
        calls = []
        bus = SimpleNamespace(port=object(), close=lambda: calls.append("closed"))
        guard_unopened_bus(bus).close()
        self.assertEqual(calls, ["closed"])

    def test_reference_yaml_limits_kept_and_scaled(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        self.assertEqual(profile.speed_mm_s, 250.)
        self.assertEqual(profile.tangential_speed_mm_s, 360.)
        self.assertAlmostEqual(profile.lead_mm, 14.4)
        self.assertEqual(profile.joint_caps_deg_s, (75.,60.,60.,60.,60.,60.))
        scaled = reference_at_speed(profile, 100.)
        lim = configured_limits(deepcopy(cfg), scaled)
        self.assertAlmostEqual(lim.max_step_mm, 2.)
        self.assertAlmostEqual(lim.max_tangential_step_mm, 2.88)
        np.testing.assert_allclose(lim.max_dq_deg, [1.5,1.2,1.2,1.2,1.2,1.2])
        self.assertAlmostEqual(lim.max_lead_mm, 5.76)
        self.assertEqual(cfg.mapping.speed_mm_s, 250.)
        with self.assertRaises(ValueError):
            reference_profile(cfg, SimpleNamespace(speed_mm_s=251.))
        with self.assertRaises(ValueError):
            configured_limits(deepcopy(cfg), replace(profile, tangential_speed_mm_s=361.))
        # Reference profile remains capped by YAML, including in read-only mode.

    def test_reference_real_planner_two_directions(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        for direction in ("vertical", "tangential"):
            self.setup_profile(profile, cfg, direction=direction)
            self.step()
            self.step(True,True)
            self.step(True,True)
            self.step(True,True,1.5)
            self.assertEqual(self.loop.commands, 2)
            self.assertTrue(all(np.linalg.norm(self.loop.state[s].previous)>0. for s in SIDES))

    def test_reference_override_preserves_joint_asymmetry(self):
        cfg = reference_fixture_settings()
        pr = reference_profile(cfg, SimpleNamespace(joint_speed_deg_s=70., accel_mm_s2=500., lead_mm=4.))
        self.assertEqual(pr.joint_caps_deg_s, (70.,60.,60.,60.,60.,60.))
        self.assertEqual(pr.accel_mm_s2, 500.)
        self.assertEqual(pr.lead_mm, 4.)


def reference_fixture_settings():
    """Regression-only fixture. Never used as a fallback to the actual YAML."""
    return SimpleNamespace(servo=SimpleNamespace(period_s=PERIOD),
        mapping=SimpleNamespace(speed_mm_s=250., speed_tangential_mm_s=360.,
            accel_mm_s2=2500., lead_per_step=2., max_lag_mm=10.),
        yaw=SimpleNamespace(speed_deg_s=15., range_deg=90., max_lag_deg=5.),
        safety=SimpleNamespace(joint_speed_deg_per_cycle=[1.5]+[1.2]*5,
            max_gap_s=.03, max_late_cycles=3,
            joint_limit_deg=[360.]*6, j5_slow_deg=20., j5_stop_deg=10.,
            shoulder_slow_mm=50., shoulder_stop_mm=20., elbow_slow_deg=20.,
            elbow_stop_deg=10., joint_limit_slow_deg=15., joint_limit_stop_deg=10., min_speed_scale=.1))


def benchmark_reference(profile, speeds, cycles, settings, *, arm="both", workspace="commissioning"):
    """Offline directional sweep: actual upstream watch/limits and real planner.

    Equal numbers of vertical and tangential cycles per speed (within 1).
    The 25 mm test region intentionally caps the path length; measured peak
    target speed can be lower than the selected speed ceiling.
    """
    from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
    selected = selected_sides(arm)
    clutches = tuple(s in selected for s in SIDES)
    print("===== TAEUK UPSTREAM REFERENCE | OFFLINE ONLY =====")
    print("Source: external/rb5-lunchbox-packing/configs/{real,robot}.yaml")
    print(f"Upstream-selected radial={profile.speed_mm_s:g} mm/s; tangential={profile.tangential_speed_mm_s:g} mm/s")
    print(f"Acceleration={profile.accel_mm_s2:g} mm/s²; joint caps={np.round(profile.joint_caps_deg_s,3)} deg/s")
    print(f"Lead ceiling={profile.lead_mm:g} mm; workspace={workspace_label(profile, workspace)} / {profile.joint_travel_deg:g} deg")
    print(f"{cycles} timed cycles per speed | arm={arm} | 20 ms deadline | no hardware I/O")
    print("radial_cap tang_cap  median_ms  p95_ms  max_ms  late/total  peak_vert_L/R   peak_tang_L/R   records  faults")
    failed = False
    for speed in speeds:
        pr = reference_at_speed(profile, speed)
        times, records, faults = [], 0, 0
        peaks = {d:{s:0. for s in SIDES} for d in ("vertical","tangential")}
        # Exact requested sample count, balanced across the two directions.
        for direction, count in (("vertical", cycles//2), ("tangential", cycles-cycles//2)):
            for begin in range(0, count, 10):
                fixture = Regression()
                try:
                    fixture.setup_profile(pr, settings, direction=direction, arm=arm, workspace=workspace)
                    fixture.step()
                    fixture.step(*clutches)
                    fixture.step(*clutches)
                except Exception as exc:
                    faults += 1
                    print(f"  {speed:g} {direction}: startup fixture rejected: {exc}", flush=True)
                    break
                for i in range(min(10,count-begin)):
                    prev = {s:fixture.loop.state[s].target.copy() for s in SIDES}
                    fixture.now += PERIOD
                    for side in SIDES:
                        fixture.obs[side] = replace(fixture.obs[side], received=fixture.now)
                    started = time.perf_counter()
                    try:
                        # Demand an in-envelope displacement from the first
                        # motion cycle. This exercises acceleration and limiting,
                        # unlike a slow leader trace capped at 30 mm/s.
                        fixture.step(*clutches, .8*pr.travel_mm/10., enforce_deadline=False)
                    except RuntimeError as exc:
                        times.append((time.perf_counter()-started)*1000)
                        faults += 1
                        print(f"  {speed:g} {direction} burst {begin//10+1}: {exc}", flush=True)
                        break
                    times.append((time.perf_counter()-started)*1000)
                    for side in selected:
                        obs, st = fixture.obs[side], fixture.loop.state[side]
                        peaks[direction][side] = max(peaks[direction][side],
                            float(np.linalg.norm(st.target-prev[side])/PERIOD))
                        model = fixture.models[side]
                        dq = model.predict(obs.q, st.target-obs.tcp[:3], dyaw_deg=0.)
                        q = obs.q + dq
                        tcp, rot = model.tcp(q)
                        fixture.obs[side] = Observation(q, np.r_[tcp+st.bias,zyx_from_rot(rot)],
                            fixture.now, obs.health)
                records += fixture.loop.commands
                fixture.loop.close()
        a = np.asarray(times)
        late = int(np.sum(a > PERIOD*1000))
        pv, pt = peaks["vertical"], peaks["tangential"]
        if len(a):
            stats = f"{np.median(a):9.3f}  {np.percentile(a,95):6.3f}  {max(a):6.3f}"
        else:
            stats = "      n/a     n/a     n/a"
        print(f"{speed:10.1f} {pr.tangential_speed_mm_s:8.1f}  {stats}  "
              f"{late:4d}/{len(a):<5d}  {pv['left']:6.1f}/{pv['right']:<6.1f}  "
              f"{pt['left']:6.1f}/{pt['right']:<6.1f}  {records:7d}  {faults:6d}", flush=True)
        failed |= bool(faults or late or len(a)!=cycles or records!=len(selected)*cycles
                       or any(pv[s] <= 0. or pt[s] <= 0. for s in selected)
                       or any(pv[s] != 0. or pt[s] != 0. for s in SIDES if s not in selected))
    print("Benchmark result: " + ("REVIEW REQUIRED" if failed else "PASS"), flush=True)
    print("Peak target speeds can be below caps because of travel, acceleration and joint limits.")
    print("Physical servo commands sent: 0", flush=True)
    return int(failed)


def benchmark(profile, speeds, cycles, *, arm="both", workspace="commissioning"):
    """Time real planner calls on the host using idealized offline feedback.

    Each 20-cycle burst starts from the same recorded poses. Updating synthetic
    feedback is outside the timed region. No follower sockets or leader ports.
    Deadline misses are counted from wall-clock time, without aborting the
    offline timing measurement. This is not a physical real-time certification.
    """
    from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
    selected = selected_sides(arm)
    clutches = tuple(s in selected for s in SIDES)
    print("===== FIVE-PROFILE OFFLINE PLANNER BENCHMARK =====")
    print("Synthetic leader and follower samples; physical transmission DISABLED")
    print(f"Timed cycles per profile: {cycles} | arm={arm} | 20 ms deadline")
    print(f"Acceleration={profile.accel_mm_s2:g} mm/s² | joint cap={profile.joint_speed_deg_s:g} deg/s")
    print(f"Workspace={workspace_label(profile, workspace)} | joint travel={profile.joint_travel_deg:g} deg | lead={profile.lead_mm:g} mm")
    print("speed_mm/s  median_ms  p95_ms  max_ms  late/total  peak_L_mm/s  peak_R_mm/s  records  faults")
    failed = False
    for speed in speeds:
        pr = replace(profile, speed_mm_s=speed)
        times, peaks, records, faults = [], {s:0. for s in SIDES}, 0, 0
        for begin in range(0, cycles, 20):
            fixture = Regression()
            fixture.setup_profile(pr, arm=arm, workspace=workspace)
            fixture.step()
            fixture.step(*clutches)
            fixture.step(*clutches)
            for i in range(min(20, cycles-begin)):
                # Increasing leader displacement; feedback follows the previous
                # recorded target with the model, not a physical or dynamic sim.
                previous = {s: fixture.loop.state[s].target.copy() for s in SIDES}
                fixture.now += PERIOD
                for side in SIDES:
                    obs = fixture.obs[side]
                    fixture.obs[side] = replace(obs, received=fixture.now)
                started = time.perf_counter()
                try:
                    fixture.step(*clutches, .1 + .06*i, enforce_deadline=False)
                except RuntimeError as exc:
                    times.append((time.perf_counter()-started)*1000)
                    faults += 1
                    print(f"  {speed:g} mm/s burst {begin//20+1}: {exc}", flush=True)
                    break
                times.append((time.perf_counter()-started)*1000)
                for side in selected:
                    obs, st = fixture.obs[side], fixture.loop.state[side]
                    peaks[side] = max(peaks[side], float(np.linalg.norm(st.target-previous[side])/PERIOD))
                    model = fixture.models[side]
                    dq = model.predict(obs.q, st.target-obs.tcp[:3], dyaw_deg=0.)
                    q = obs.q + dq
                    tcp, rot = model.tcp(q)
                    fixture.obs[side] = Observation(q, np.r_[tcp+st.bias, zyx_from_rot(rot)],
                        fixture.now, obs.health)
            records += fixture.loop.commands
            fixture.loop.close()
        a = np.asarray(times)
        late = int(np.sum(a > PERIOD*1000))
        print(f"{speed:10.2f}  {np.median(a):9.3f}  {np.percentile(a,95):6.3f}  "
              f"{max(a):6.3f}  {late:4d}/{len(a):<5d}  "
              f"{peaks['left']:11.3f}  {peaks['right']:11.3f}  {records:7d}  {faults:6d}", flush=True)
        incomplete = (len(a) != cycles or records != len(selected)*cycles
                      or any(peaks[s] <= 0. for s in selected)
                      or any(peaks[s] != 0. for s in SIDES if s not in selected))
        if incomplete:
            print("  INCOMPLETE: unexpected selected-arm records or motion.", flush=True)
        failed |= bool(faults or late or incomplete)
    print("Benchmark result: " + ("REVIEW REQUIRED" if failed else "PASS"), flush=True)
    print("Physical servo commands sent: 0")
    return 1 if failed else 0


def geometry_regression():
    """Exercise the installed headless collision model without network or serial I/O."""
    root = Path(__file__).resolve().parents[1]
    _, rotations = mounts(root / "configs/direct_rb5_mounts.json")
    guard = HeadlessClearance(rotations)
    q = {"left": [197.32, -63.52, -79.95, 52.77, -31.8, 247.95],
         "right": [153.62, 65.97, 81.43, -66.68, 154.57, 1.5]}
    obs = {s: SimpleNamespace(q=np.array(q[s])) for s in SIDES}
    print("HEADLESS GEOMETRY REGRESSION — recorded poses; no hardware I/O")
    print(f"Existing collision pairs: {len(guard.gate.pairs)}")
    guard.validate(obs, {})
    print("Measured state: clearance passed in the model")
    # Small joint increments for smoke/timing only, not actual servo targets.
    for size in (0.05, 0.2, 0.5):
        dq = np.array([size, 0., 0., 0., 0., 0.])
        times = []
        for _ in range(20):
            start = time.perf_counter()
            guard.validate(obs, {s:dq for s in SIDES})
            times.append((time.perf_counter()-start)*1000)
        print(f"dual sweep {size:g} deg: median={np.median(times):.3f} ms p95={np.percentile(times,95):.3f} ms max={max(times):.3f} ms")
    print("Geometry regression: passed at these recorded poses only.")
    print("Physical servo commands sent: 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regression", action="store_true")
    mode.add_argument("--geometry-regression", action="store_true",
                      help="offline installed geometry smoke/timing check; no hardware I/O")
    mode.add_argument("--benchmark", action="store_true", help="offline five-profile timing test")
    mode.add_argument(
        "--transmit",
        action="store_true",
        help="explicit physical transmission using Taeuk settings and MuJoCo",
    )
    parser.add_argument("--profile", choices=("commissioning","taeuk"), default="commissioning",
                        help="taeuk reads upstream real/robot YAML; required for physical transmission")
    parser.add_argument("--arm", choices=("left","right","both"),
                        help="select planner arm(s); overrides DASL_ARM (default both)")
    parser.add_argument("--workspace", choices=("rectangular","commissioning"),
                        help="reuse DASL rectangular box (live default); commissioning retains the old radius")
    parser.add_argument("--check-clearance", action="store_true",
                        help="also run existing headless geometry checks during recording-only live operation")
    parser.add_argument("--leader-port", default="/dev/rby1_leader_arm", help="RB-Y1 serial device")
    parser.add_argument("--speed-mm-s", "--speed", type=float, help="Cartesian radial/vertical cap")
    parser.add_argument("--tangential-speed", dest="tangential_speed_mm_s", type=float,
                        help="separate tangential cap (Taeuk profile only)")
    parser.add_argument("--joint-speeds", dest="joint_caps_deg_s", nargs=6, type=float,
                        metavar="DEG_S", help="six per-joint caps (Taeuk profile only)")
    parser.add_argument("--accel-mm-s2", "--accel", type=float, help="acceleration ceiling")
    parser.add_argument("--joint-speed-deg-s", "--joint-speed", type=float, help="uniform joint speed ceiling")
    parser.add_argument("--travel-mm", "--travel", type=float, help="legacy commissioning sphere radius (max 25); not used in rectangular mode")
    parser.add_argument("--joint-travel-deg", "--joint-travel", type=float, help="joint envelope (max 20)")
    parser.add_argument("--lead-mm", "--lead", type=float, help="target lead ceiling")
    parser.add_argument("--debug-hz", type=float, default=5., help="status frequency, 0 < Hz <= 5")
    parser.add_argument("--benchmark-speeds", type=float, nargs=5, metavar="MM_S",
                        help="five distinct speed caps; default 20/40/60/80/100%% of --speed")
    parser.add_argument("--benchmark-cycles", type=int, default=100,
                        help="cycles per profile, 20 to 5000 (default 100)")
    args = parser.parse_args()
    if args.geometry_regression:
        geometry_regression()
        return

    if args.transmit and args.profile != "taeuk":
        parser.error("--transmit requires --profile taeuk")
    if args.regression:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Regression))
        raise SystemExit(not result.wasSuccessful())
    if args.check_clearance and (args.regression or args.benchmark):
        parser.error("--check-clearance is for live operation")
    if args.profile == "commissioning" and (args.tangential_speed_mm_s is not None
                                            or args.joint_caps_deg_s is not None):
        parser.error("separate tangential/per-joint caps require the Taeuk profile")
    try:
        arm = arm_from_args(args)
        workspace = workspace_from_args(args)
        settings = upstream_settings() if args.profile == "taeuk" else None
        profile = reference_profile(settings, args) if settings is not None else profile_from_args(args)
        if not np.isfinite(args.debug_hz) or not 0 < args.debug_hz <= 5.:
            raise ValueError("--debug-hz must be in (0, 5]")
        if not 20 <= args.benchmark_cycles <= 5000:
            raise ValueError("--benchmark-cycles must be 20 to 5000")
        if args.benchmark_speeds is not None and not args.benchmark:
            raise ValueError("--benchmark-speeds requires --benchmark")
        if args.benchmark:
            speeds = args.benchmark_speeds or [profile.speed_mm_s*i/5 for i in range(1,6)]
            if len(set(speeds)) != 5:
                raise ValueError("five distinct benchmark speeds required")
            for speed in speeds:
                if not np.isfinite(speed) or not 0 < speed <= profile.speed_mm_s + 1e-9:
                    raise ValueError("benchmark speed exceeds the selected profile cap")
                if type(profile) is OperatingProfile:
                    replace(profile, speed_mm_s=speed)
                else:
                    reference_at_speed(profile, speed)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.benchmark:
        if isinstance(profile, ReferenceProfile):
            raise SystemExit(benchmark_reference(profile, speeds, args.benchmark_cycles, settings, arm=arm, workspace=workspace))
        raise SystemExit(benchmark(profile, speeds, args.benchmark_cycles, arm=arm, workspace=workspace))
    live(
        profile,
        args.debug_hz,
        args.leader_port,
        arm=arm,
        physical=args.transmit,
        workspace=workspace,
        check_clearance=args.check_clearance,
    )


if __name__ == "__main__":
    main()
