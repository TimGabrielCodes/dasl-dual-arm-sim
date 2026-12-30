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
# The previous physical branches distinguish following from idle tracking.
TRACKING_ACTIVE_DEG = 0.5
TRACKING_IDLE_DEG = 0.1


class MotionInterrupted(RuntimeError):
    """A proposal was discarded; stop and require a deliberate clutch reset."""


class StaleLeaderFrame(RuntimeError):
    """No fresh leader data; no motion may be submitted for this cycle."""


TRAVEL_MM = 25.0
JOINT_TRAVEL_DEG = 20.0
EXPANDED_JOINT_TRAVEL_MAX = 60.0
EXPANDED_LOWER_MM = (-1650., -1300., -50.)
EXPANDED_UPPER_MM = (1650., 150., 2550.)
LEAD_MM = 2.0
PHYSICAL_TRANSMISSION_IMPLEMENTED = True
ARM_SELECTIONS = {"left": ("left",), "right": ("right",), "both": SIDES}


def selected_sides(arm):
    if arm not in ARM_SELECTIONS:
        raise ValueError(f"unknown arm selection {arm!r}; use left, right or both")
    return ARM_SELECTIONS[arm]


def configured_send_gap(settings, arm, dual_send_gap_ms=None):
    """Explicit dual-arm commissioning candidate; preserve the upstream default."""
    selected_sides(arm)
    base = float(settings.safety.max_gap_s)
    if not np.isfinite(base) or base < PERIOD:
        raise ValueError("invalid upstream send gap")
    if dual_send_gap_ms is None:
        return base
    if arm != "both":
        raise ValueError("dual send gap requires --arm both")
    requested = float(dual_send_gap_ms) / 1000.
    if not np.isfinite(requested) or not base <= requested <= .060:
        raise ValueError("dual send gap must be between upstream gap and 60 ms")
    return requested


def recording_timing(values=None):
    """Recording-only timing; physical planner and SDK unchanged."""
    if values is None:
        return PERIOD, PERIOD
    period, gap = (float(v) / 1000. for v in values)
    if not (np.isfinite(period) and np.isfinite(gap)
            and PERIOD <= period <= gap <= MAX_AGE):
        raise ValueError(
            "record timing requires 20 <= period <= gap <= 50 ms"
        )
    return period, gap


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
    expanded_workspace: bool = False

    def __post_init__(self):
        vals = np.asarray((self.speed_mm_s, self.tangential_speed_mm_s,
                           self.accel_mm_s2, self.lead_mm, self.travel_mm,
                           self.joint_travel_deg, *self.joint_caps_deg_s), float)
        joint_cap = EXPANDED_JOINT_TRAVEL_MAX if self.expanded_workspace else JOINT_TRAVEL_DEG
        if (not isinstance(self.expanded_workspace, bool)
                or len(self.joint_caps_deg_s) != 6 or not np.isfinite(vals).all()
                or np.any(vals <= 0) or self.travel_mm > TRAVEL_MM
                or self.joint_travel_deg > joint_cap):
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
    expanded = getattr(args, "workspace", None) == "expanded"
    joint_travel = getattr(args, "joint_travel_deg", None)
    if expanded and joint_travel is None:
        raise ValueError("expanded workspace requires explicit --joint-travel-deg")
    cap = EXPANDED_JOINT_TRAVEL_MAX if expanded else JOINT_TRAVEL_DEG
    return ReferenceProfile(speed, tangential, accel, tuple(caps), lead,
        lower(getattr(args, "travel_mm", None), TRAVEL_MM, "offline Cartesian envelope"),
        lower(joint_travel, cap, "relative joint-travel envelope"),
        expanded_workspace=expanded)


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
    if requested in ("rectangular", "expanded") and explicit_travel:
        raise ValueError("--travel/DASL_TRAVEL_MM is a spherical cap; unset it in rectangular mode")
    if requested not in ("rectangular", "commissioning", "expanded"):
        raise ValueError("unknown workspace")
    return requested


class ExpandedRectangularRange:
    """Explicit asymmetric workspace in workstation axes about the starting TCP."""
    def __init__(self, origin, rotation):
        self.origin = vector(origin, 3)
        self.R = np.asarray(rotation, dtype=float).copy()
        if (self.R.shape != (3, 3) or not np.isfinite(self.R).all()
                or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(self.R), 1.0, atol=1e-8)):
            raise ValueError("invalid workspace rotation")

    def world_offset(self, p):
        return self.R @ (vector(p, 3) - self.origin)

    def clamp(self, p):
        offset = np.clip(self.world_offset(p), EXPANDED_LOWER_MM, EXPANDED_UPPER_MM)
        return self.origin + self.R.T @ offset


def workspace_factory(rotations, profile, mode):
    from dasl_rb5_sim.safety.rectangular_workspace import RectangularRange
    if mode == "expanded":
        if not isinstance(profile, ReferenceProfile) or not profile.expanded_workspace:
            raise ValueError("expanded workspace requires explicit Taeuk profile")
        return lambda side, p: ExpandedRectangularRange(p, rotations[side])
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
    if workspace == "expanded":
        return f"expanded world XYZ {EXPANDED_LOWER_MM} to {EXPANDED_UPPER_MM} mm"
    if workspace == "rectangular":
        from dasl_rb5_sim.safety.rectangular_workspace import RECT_HALF_MM
        return f"rectangular world XYZ +/-{RECT_HALF_MM} mm (no spherical radius)"
    return f"commissioning radius {profile.travel_mm:g} mm"


def print_profile(profile, limits, *, physical=False, workspace="commissioning", clearance=False, settings=None, arm="both", dual_send_gap_ms=None, record_timing=None):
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
    period, deadline = recording_timing(record_timing)
    print(f"Control frequency: {1/period:g} Hz")
    if physical:
        gap = configured_send_gap(settings, arm, dual_send_gap_ms)
        print(f"Timing: {PERIOD*1000:g} ms nominal; send gap "
              f"{gap*1000:g} ms; "
              f"stop at {settings.safety.max_late_cycles} consecutive late cycles")
        print(f"Upstream per-submission limit: {settings.safety.max_gap_s*1000:g} ms")
        if dual_send_gap_ms is not None:
            print("Timing override: explicit dual-arm commissioning candidate")
    elif record_timing is not None:
        print(f"Timing policy: {period*1000:g} ms recording period; "
              f"{deadline*1000:g} ms deadline; 20 ms planner timestep")
    else:
        print("Timing policy: strict 20 ms (recording benchmark)")
    print("Transmission: " + ("REQUESTED | configured joint limits and geometry gates required" if physical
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


    def pair_separated(self, observations, increments):
        """Conservative inter-arm bound over independent joint progress.

        Existing sampled sweeps must pass first. If this extra bound cannot
        establish separation in the model, use the established serial path.
        This is not a guarantee about the real controller's path or stopping.
        """
        import mujoco as mj
        model, trial = self.scene.model, self.gate.trial
        # The scene has exactly the same checked model, pairs and thresholds.
        trial.qpos[:] = self.scene.data.qpos
        for side in SIDES:
            trial.qpos[self.bridge.qpos_addresses[side]] = self.convert(
                vector(observations[side].q, 6))
        mj.mj_kinematics(model, trial)
        # A proximal-to-distal telescoping bound: prior proximal rotations
        # carry the downstream joint anchor and geometry together. Each
        # hinge moves a point by at most |angle| * distance from its anchor.
        joints = {}
        for side in SIDES:
            for jid, angle in zip(self.bridge.joint_ids[side],
                                  np.radians(vector(increments[side], 6))):
                body = int(model.jnt_bodyid[jid])
                if body in joints:
                    return False
                joints[body] = (int(jid), abs(float(angle)))
        movement = {}
        def bound(g):
            if g in movement:
                return movement[g]
            radius = float(model.geom_rbound[g])
            if (int(model.geom_type[g]) not in
                    (int(mj.mjtGeom.mjGEOM_BOX), int(mj.mjtGeom.mjGEOM_MESH))
                    or not np.isfinite(radius) or radius <= 0):
                return float("inf")
            body = int(model.geom_bodyid[g])
            distance = 0.
            while body:
                if body in joints:
                    jid, angle = joints[body]
                    distance += angle * (
                        np.linalg.norm(trial.geom_xpos[g] - trial.xanchor[jid])
                        + radius)
                body = int(model.body_parentid[body])
            movement[g] = distance
            return distance
        checked = False
        for a, b, limit, inclusive, label in self.gate.pairs:
            if label != "Inter-arm clearance":
                continue
            checked = True
            required = limit + bound(a) + bound(b) + .001
            if not np.isfinite(required) or required >= 10.:
                return False
            distance = mj.mj_geomDistance(model, trial, a, b, 10., None)
            if not np.isfinite(distance) or distance <= required:
                return False
        return checked


class PhysicalBackend:
    """Uses Taeuk's unmodified RB5 wrapper and its configured servo arguments.

    A successful SDK send is a submission, not an execution acknowledgement.
    Stop acknowledgement and fresh idle verification are separate.
    """
    def __init__(self, rb5, side):
        self.rb5, self.side = rb5, side
        self.counts = dict(begin=0, send=0, end=0, stop=0)
        self._ack_disabled_possible = False
        from dasl_rb5_sim.hardware.tcp_config import check_reconfirmed_offset
        offset, rotation = rb5.tcp_offset()
        check_reconfirmed_offset(side, offset, rotation)

    def _success(self, result, operation):
        if result is None or result.type() != self.rb5.rb.ReturnType.Success:
            raise RuntimeError(f"{self.side}: {operation} failed or unacknowledged")

    def begin_streaming(self):
        self.rb5.check_errors()
        # Include an uncertain failure while entering no-ACK streaming.
        self._ack_disabled_possible = True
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
        if self._ack_disabled_possible:
            # Same SDK stop command, submitted before ACK restoration.
            # eval checks the SDK socket-send result. No-ACK success is
            # NOT confirmation that the arm has stopped.
            result = b.robot.eval(b.rc, "task stop",
                                  timeout=0.5, return_on_error=True)
            self._success(result, "initial task_stop submission")

            # RBPodo 0.16.14 can block here. The lifecycle's existing stop
            # deadline remains fail-closed; do not mark the stop confirmed.
            if not b.robot.enable_waiting_ack(b.rc):
                raise RuntimeError(f"{self.side}: ACK restoration failed")
            self._ack_disabled_possible = False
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
        self._channel_locks = {s: threading.Lock() for s in self.selected}
        self._pair_queues = {}

    def begin(self, side):
        if self.fault or side not in self.selected or side in self.stopping:
            raise RuntimeError(f"{side}: stream not permitted")
        if side not in self.active:
            self.active.add(side)  # Include uncertain begin failures in fault-stop.
            self.backends[side].begin_streaming()

    def send(self, side, xyz, rpy, *, before=None):
        with self._channel_locks[side]:
            if self.fault or side not in self.active or side in self.stopping:
                raise RuntimeError(f"{side}: stream not permitted")
            result = before() if before is not None else None
            self.backends[side].send_servo(xyz, rpy)
            self.backends[side].check_errors()
            return result

    def run_pair(self, submit, timeout):
        """Two persistent daemon workers, one command channel per arm."""
        from concurrent.futures import Future, wait, FIRST_EXCEPTION
        if self.fault or self.active != set(SIDES) or self.stopping:
            raise RuntimeError("paired stream not permitted")
        if not self._pair_queues:
            def worker(q):
                while True:
                    job = q.get()
                    if job is None:
                        return
                    future, fn = job
                    try:
                        future.set_result(fn())
                    except BaseException as exc:
                        future.set_exception(exc)
            for side in SIDES:
                q = self._pair_queues[side] = queue.Queue()
                threading.Thread(target=worker, args=(q,),
                                 name=f"{side}-paired-servo", daemon=True).start()
        ready, cancel = threading.Event(), threading.Event()
        futures = {s: Future() for s in SIDES}
        def job(side):
            ready.wait()
            if cancel.is_set():
                raise RuntimeError("paired submission cancelled")
            try:
                return submit(side, cancel)
            except BaseException:
                cancel.set()
                raise
        results, errors = {}, []
        try:
            for side in SIDES:
                self._pair_queues[side].put_nowait(
                    (futures[side], lambda side=side: job(side)))
            ready.set()
            _, incomplete = wait(futures.values(), timeout=timeout,
                                 return_when=FIRST_EXCEPTION)
        finally:
            # An undispatched job must not start after the caller leaves.
            cancel.set()
            ready.set()
        for side, future in futures.items():
            if future in incomplete:
                errors.append(f"{side}: paired submission incomplete at wait deadline")
            if future.done():
                try:
                    results[side] = future.result()
                except BaseException as exc:
                    errors.append(f"{side}: {exc}")
        return results, errors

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
                # Never race a stop against an in-flight SDK call on the
                # same Cobot/ResponseCollector. A hung call remains unconfirmed.
                with self._channel_locks[side]:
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
            for q in self._pair_queues.values():
                q.put_nowait(None)

    def _poll_stops(self, observations):
        now = self.clock()
        for side, st in list(self.stopping.items()):
            if now > st.deadline:
                obs = observations.get(side)
                ack = "pending"

                if st.future.done():
                    try:
                        st.future.result()
                        ack = "acknowledged"
                    except BaseException as exc:
                        ack = f"failed: {exc}"

                detail = "no observation"

                if obs is not None:
                    detail = (
                        f"state={obs.robot_state}, "
                        f"age={(now-obs.received)*1000:.1f} ms, "
                        f"tracking="
                        f"{obs.health.tracking_error_deg:.6f} deg, "
                        f"health={obs.health.ok}, "
                        f"reasons={obs.health.reasons}, "
                        f"collision_history="
                        f"{getattr(obs, 'collision_history', None)}"
                    )

                self.stop_errors[side] = (
                    f"stop/idle verification timeout; "
                    f"ack={ack}; "
                    f"idle_samples={st.idle_count}; "
                    f"{detail}"
                )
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
    collision_history: int = 0


def reviewed_history_view(obs, reviewed):
    """Treat only the specifically reviewed historical code as advisory."""
    if reviewed not in (1, 2, 3) or obs.collision_history != reviewed:
        return obs
    reason = f"previous out-collision state {reviewed}"
    if obs.health.reasons.count(reason) != 1:
        return obs
    remaining = tuple(r for r in obs.health.reasons if r != reason)
    return replace(obs, health=replace(obs.health, state_ok=not remaining,
                                       reasons=remaining))


def confirm_physical_startup(pair, review, *, ask=None):
    """Single operator confirmation before command channels open."""
    prompt = (
        "Confirm selected arms, startup poses, clear workspace "
        "and physical stop readiness"
    )

    if any(o.collision_history for o in review.values()):
        prompt += (
            "; confirm any displayed historical collision was investigated, "
            "resolved and controller alarm acknowledged"
        )

    prompt += ". Type ARM: "

    if (input if ask is None else ask)(prompt) != "ARM":
        return False

    pair.complete_collision_review(review, confirmed=True)

    return True


def reference_state(obs, *, required=False):
    # Taeuk's StateReader.latest(): plan from jnt_ref and tcp_ref.
    # Legacy synthetic recording fixtures have no reference packet.
    if obs.q_ref is None and obs.tcp_ref is None and not required:
        return vector(obs.q, 6), vector(obs.tcp, 6)
    if obs.q_ref is None or obs.tcp_ref is None:
        raise RuntimeError("missing controller reference telemetry")
    return vector(obs.q_ref, 6), vector(obs.tcp_ref, 6)


def check_observation(side, obs, now, *, active=False):
    if not 0 <= now - obs.received <= MAX_AGE:
        raise RuntimeError(f"{side}: stale controller telemetry")
    if not obs.health.ok:
        raise RuntimeError(f"{side}: controller fault {obs.health.reasons}; "
                           f"tracking={obs.health.tracking_error_deg:.3f} deg")
    limit = TRACKING_ACTIVE_DEG if active else TRACKING_IDLE_DEG
    if obs.health.tracking_error_deg > limit:
        error = obs.health.tracking_error_deg
        raise RuntimeError(f"{side}: tracking {error:.3f} deg > {limit:g} deg "
                           f"({'active' if active else 'idle'})")
    vector(obs.q, 6)
    vector(obs.tcp, 6)



# Planning reserve, not a physical stopping-distance guarantee.
PLANNING_RESERVE_MM = 10.0


def bounded_expanded_candidate(
    previous_target, goal, reference, q, model,
    workspace, limits, watch, previous_step,
    lead_mm, lower, upper
):
    from dasl_rb5_sim._teleop.mapping import clip_step
    from dasl_rb5_sim.control.dual_cycle import (
        Candidate, CycleKinematics, plan_candidate
    )

    previous = np.asarray(previous_target, float)
    reference = np.asarray(reference, float)
    prev_step = np.asarray(previous_step, float)

    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)

    base = np.asarray(
        workspace.world_offset(previous), float
    )

    R = np.column_stack([
        workspace.world_offset(previous + e) - base
        for e in np.eye(3)
    ])

    if not np.allclose(
        R.T @ R, np.eye(3), rtol=0., atol=1e-8
    ):
        raise ValueError("Invalid workspace transformation")

    if np.any(base < lower-1e-6) or np.any(base > upper+1e-6):
        return Candidate(
            None, None,
            "Previous target outside hard workspace",
            None
        )

    # Reserve space inside the hard boundary without
    # commanding an unexpected inward jump.
    lo = np.minimum(lower + PLANNING_RESERVE_MM, base)
    hi = np.maximum(upper - PLANNING_RESERVE_MM, base)

    world_goal = workspace.world_offset(goal)

    limited_goal = (
        previous
        + R.T @ (np.clip(world_goal, lo, hi) - base)
    )

    cached = CycleKinematics(model)

    c = plan_candidate(
        previous, limited_goal, reference, q,
        cached, workspace, limits, watch,
        prev_step, lead_mm
    )

    if c.reason not in (
        None, "Approved joint lead exceeded"
    ):
        return c

    requested = np.asarray(c.plan.target, float)
    requested_world = workspace.world_offset(requested)

    step = requested - previous
    step_world = R @ step

    # Conservative discrete target braking.
    a = float(limits.max_dstep_mm) / np.sqrt(3.)
    brake_t = 1.

    if a > 0.:
        for i, v in enumerate(step_world):
            if abs(v) < 1e-12:
                continue

            distance = max(
                0.,
                hi[i]-base[i] if v > 0
                else base[i]-lo[i]
            )

            cap = (
                2.*distance /
                (1.+np.sqrt(1.+2.*distance/a))
            )

            brake_t = min(brake_t, cap/abs(v))

    # Preserve ordinary upstream targets when valid.
    if (
        c.reason is None
        and brake_t >= 1.
        and np.all(requested_world >= lo-1e-7)
        and np.all(requested_world <= hi+1e-7)
    ):
        return c

    dq0 = cached.predict(
        q, previous-reference, dyaw_deg=0.
    )

    dq1 = cached.predict(
        q, requested-reference, dyaw_deg=0.
    )

    caps = np.asarray(limits.max_dq_deg, float)

    if not all(
        np.isfinite(v).all()
        for v in (requested, step, dq0, dq1, caps)
    ):
        return Candidate(
            None, None, "non-finite guarded target", c.plan
        )

    # Find the valid portion of the proposed segment.
    first, last = 0., brake_t

    constraints = list(zip(base, step_world, lo, hi))

    constraints += list(zip(
        dq0, dq1-dq0, -caps, caps
    ))

    for start, delta, low, high in constraints:

        if abs(delta) < 1e-12:

            if not low-1e-10 <= start <= high+1e-10:
                return Candidate(
                    None, None,
                    "No bounded target on planned segment",
                    c.plan
                )

            continue

        x, y = sorted((
            (low-start)/delta,
            (high-start)/delta
        ))

        first = max(first, x)
        last = min(last, y)

    if first > last or last < 0.:
        return Candidate(
            None, None,
            "No bounded target on planned segment",
            c.plan
        )

    t = float(np.clip(last, 0., 1.))

    target = previous + t*step
    next_step = target - previous

    dq = cached.predict(
        q, target-reference, dyaw_deg=0.
    )

    step_dq = cached.predict(
        q, next_step, dyaw_deg=0.
    )

    if (
        not np.isfinite(dq).all()
        or not np.isfinite(step_dq).all()
    ):
        return Candidate(
            None, None, "non-finite guarded target", c.plan
        )

    if (
        np.any(np.abs(dq) > caps+1e-9)
        or np.any(np.abs(step_dq) > caps+1e-9)
        or np.linalg.norm(target-reference) > lead_mm+1e-8
        or np.linalg.norm(workspace.clamp(target)-target) > 1e-6
        or np.any(workspace.world_offset(target) < lo-1e-7)
        or np.any(workspace.world_offset(target) > hi+1e-7)
    ):
        return Candidate(
            None, None,
            "Guarded target failed final checks",
            c.plan
        )

    if (
        limits.max_dstep_mm > 0.
        and np.linalg.norm(next_step-prev_step)
            > limits.max_dstep_mm+1e-8
    ):
        return Candidate(
            None, None,
            "Guarded target would exceed acceleration cap",
            c.plan
        )

    scale, _ = watch.speed_scale(
        np.asarray(q)+dq, cached
    )

    limited_step = clip_step(
        next_step, previous,
        limits.max_step_mm*scale,
        limits.max_tangential_step_mm*scale
    )

    if np.linalg.norm(limited_step-next_step) > 1e-6:
        return Candidate(
            None, None,
            "Guarded target would exceed speed cap",
            c.plan
        )

    stop = watch.stop_reason(
        watch.margins(np.asarray(q)+dq, cached)
    )

    if stop:
        return Candidate(None, None, str(stop), c.plan)

    plan = SimpleNamespace(**vars(c.plan))
    plan.target = target.copy()
    plan.max_dq = float(np.max(np.abs(dq)))

    plan.flags = {
        **plan.flags,
        "direct_guard": True
    }

    return Candidate(target, dq, None, plan)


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
                 clock=time.monotonic, lifecycle=None, workspace="commissioning", clearance=None,
                 dual_send_gap_ms=None, record_timing=None):
        from dasl_rb5_sim.hardware.tcp_config import startup_bias
        self.clock = clock
        self.profile = profile if profile is not None else OperatingProfile()
        self.workspace_mode = workspace
        if workspace not in ("commissioning", "rectangular", "expanded"):
            raise ValueError("unknown workspace")
        if getattr(self.profile, "expanded_workspace", False) != (workspace == "expanded"):
            raise ValueError("profile/workspace expansion mismatch")
        if workspace == "expanded" and clearance is None:
            raise RuntimeError("expanded workspace requires MuJoCo clearance")
        self.clearance = clearance
        self.clearance_status = "NOT EVALUATED"
        self._geometry_cache = set()
        self.settings = settings
        self.models, self.watch, self.limits = models, watch, limits
        self._cycle_models = None
        self.max_submission_s = float(settings.safety.max_gap_s)
        self.max_gap_s = configured_send_gap(settings, arm, dual_send_gap_ms)
        self.max_late_cycles = int(settings.safety.max_late_cycles)
        if not np.isfinite(self.max_gap_s) or self.max_gap_s < PERIOD or self.max_late_cycles < 1:
            raise ValueError("invalid upstream send timing settings")
        self.last_motion_profile = dict(
            plan_s=0., geom_s=0., geom_calls=0,
            geom_max_dq=0., refresh_s=0., guarded=0
        )
        self.last_send = {}
        self.last_gap = {}
        self.last_send_pair_age = {}
        self.paired_dispatch = False
        self.last_dispatch_mode = "serial"
        # Prepared backend, no first servo submission yet. Old startup policy:
        # prepare after existing sends, plan on a subsequent fresh cycle.
        self.startup_anchors = {}
        from dasl_rb5_sim.safety.right_arm_supervisor import RejectionLatch, TelemetryWatchdog
        self.latches = {s: RejectionLatch() for s in SIDES}
        self.leader_watch = TelemetryWatchdog(MAX_AGE, settings.safety.max_leader_fails)
        self.late_cycles = 0
        self.hand_factory, self.idle_filter = hand_factory, idle_filter
        self.arm = arm
        self.selected = selected_sides(arm)
        self.lifecycle = lifecycle if lifecycle is not None else CoordinatedStop(arm=arm)

        if record_timing is not None and (
            self.lifecycle.physical or arm != "both" or clearance is None
        ):
            raise ValueError(
                "custom recording timing requires recording-only dual-arm clearance"
            )

        self.record_period_s, self.record_deadline_s = recording_timing(record_timing)
        self.record_timing_enabled = record_timing is not None
        self.record_last_send = {}
        self.record_gap_max_s = 0.
        self.record_gap_count = 0
        self.record_gap_misses = 0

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
        self.interruption_count = 0
        self.last_interruption = None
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
        # Cache only exact inputs within the current control cycle.
        # Any changed measured joint position or increment requires
        # a fresh MuJoCo geometry validation.
        cache_key = None
        if self.lifecycle.physical:
            cache_key = (
                tuple(
                    (side, vector(observations[side].q, 6).tobytes())
                    for side in SIDES
                ),
                tuple(
                    (side, vector(increments[side], 6).tobytes())
                    for side in SIDES if side in increments
                ),
            )
            if cache_key in self._geometry_cache:
                self.clearance_status = "CHECKED (exact-state reuse)"
                return

        self.clearance_status = "CHECKING"
        timing = self.last_motion_profile

        timing["geom_calls"] += 1

        timing["geom_max_dq"] = max(
            timing["geom_max_dq"],
            max(
                (float(np.max(np.abs(v)))
                 for v in increments.values()),
                default=0.
            )
        )

        started = time.perf_counter()

        try:
            self.clearance.validate(observations, increments)
            if cache_key is not None:
                self._geometry_cache.add(cache_key)
        except BaseException:
            self.clearance_status = "REJECTED"
            raise
        finally:
            timing["geom_s"] += time.perf_counter()-started

        self.clearance_status = "CHECKED (sampled model)"

    def _check_workspace(self, side, position, description, *, proposed=False):
        """Use exactly the planner's existing workspace, not new numeric bounds."""
        position = vector(position, 3)
        clamped = vector(self.state[side].workspace.clamp(position.copy()), 3)
        if np.linalg.norm(clamped-position) > 1e-6:
            error = MotionInterrupted if proposed and self.lifecycle.physical else RuntimeError
            workspace = self.state[side].workspace
            detail = ""
            world_offset = getattr(workspace, "world_offset", None)
            if callable(world_offset):
                actual = vector(world_offset(position), 3)
                allowed = vector(world_offset(clamped), 3)
                excess = actual - allowed
                detail = (f" | world XYZ={np.round(actual, 4)} mm"
                          f" | nearest allowed={np.round(allowed, 4)} mm"
                          f" | excess={np.round(excess, 4)} mm")
            raise error(f"{side}: {description} outside DASL workspace{detail}")

    def _check_feedback(self, side, obs):
        # A prepared arm has not moved yet. Stopping arms may still be
        # settling, but _poll_stops always requires the idle tolerance.
        following = self.lifecycle.physical and (
            side in self.last_send or
            side in self.lifecycle.stopping)
        check_observation(side, obs, self.clock(), active=following)

    def _interrupt(self, reason):
        """Reuse the old rejection latch; never restart while clutches are held."""
        if self.lifecycle.fault:
            raise RuntimeError(f"latched fault: {self.lifecycle.fault}")
        for side in self.selected:
            self.latches[side].reject([str(reason)])
            self.lifecycle.release(side)
            st = self.state[side]
            st.released = False
            st.hand = st.goal = None
            st.previous = np.zeros(3)
        self.startup_anchors.clear()
        self.last_send.clear()
        self.last_gap.clear()
        self.last_send_pair_age.clear()
        self.late_cycles = 0
        self.last_proposed = {}
        self.last_gate = f"HOLD (release both clutches after confirmed idle): {reason}"
        self.last_interruption = str(reason)
        self.interruption_count += 1
        self.rejected_cycles += 1

    def pause_stale_leader(self, reason, observations):
        """A stale leader never supplies a target or a clutch decision."""
        if not self.lifecycle.physical:
            raise RuntimeError(str(reason))
        self.last_pressed = None
        self.clearance_status = "NOT EVALUATED"
        self._interrupt(reason)
        try:
            # The originating observation can be old if a reread failed.
            # Never use it to certify idle. Poll only fresh samples and validate
            # all controller fields when both observations are still current.
            now = self.clock()
            ages = [now - observations[s].received for s in SIDES]
            if not all(np.isfinite(a) and a >= 0 for a in ages):
                raise RuntimeError("invalid controller timestamps during hold")
            if all(a <= MAX_AGE for a in ages):
                self.lifecycle.observe(observations)
                for side in SIDES:
                    self._check_feedback(side, observations[side])
            else:
                self.lifecycle._poll_stops(observations)
                if self.lifecycle.stop_errors:
                    raise RuntimeError(f"STOP NOT CONFIRMED: {self.lifecycle.stop_errors}")
            self.leader_watch.record_failure(str(reason))
            if self.leader_watch.faulted:
                raise RuntimeError(f"leader watchdog: {self.leader_watch.reason}")
        except BaseException as exc:
            self.last_gate = f"REJECTED: {exc}"
            self.lifecycle.trip(exc)
            raise

    def _wait_for_release(self, pressed, observations, latest):
        if not any(self.latches[s].latched for s in self.selected):
            return False
        # No motion while a stop is pending, including a peer stop. Check
        # actual feedback and zero-motion clearance before clearing the latch.
        margin_holds = []

        for side in SIDES:
            obs = observations[side]

            measured_hold = self._check_pose(
                side, obs, np.zeros(6),
                recovery_hold=True
            )

            q_ref, tcp_ref = reference_state(
                obs, required=True
            )

            reference_hold = self._check_pose(
                side,
                replace(obs, q=q_ref, tcp=tcp_ref),
                np.zeros(6),
                recovery_hold=True
            )

            if measured_hold:
                margin_holds.append(
                    f"{side} measured: {measured_hold}"
                )

            if reference_hold:
                margin_holds.append(
                    f"{side} reference: {reference_hold}"
                )

        self._check_clearance(observations, {})

        if margin_holds:
            # Keep both streams disabled. Continue monitoring
            # stop acknowledgement, health and collision geometry.
            self.last_gate = (
                "HOLD (joint stop margin; streams disabled; "
                "valid feedback and both clutches released required): "
                + "; ".join(margin_holds)
            )

            return True

        if not self.lifecycle.stopping and not any(pressed.values()):
            current = self._check_frame(latest())
            self.last_pressed = current.copy()
            check_selected_clutches(current, self.selected)
            if any(current.values()):
                self.last_gate = "HOLD (clutch changed before recovery confirmation)"
                return True
            for side in SIDES:
                self._check_feedback(side, observations[side])
            for side in self.selected:
                self.latches[side].observe_clutch(False)
                self._release(side, observations[side])
            self.last_gate = "HOLD (fresh idle and clutch release confirmed; ready for next press)"
        else:
            self.last_gate = "HOLD (waiting for both clutches released and confirmed idle)"
        return True

    def _verify_startup(self, side, obs, anchor):
        q_ref, _ = reference_state(obs, required=True)
        if (obs.robot_state != 1 or np.max(np.abs(obs.q-anchor[0])) > .05
                or np.max(np.abs(q_ref-anchor[1])) > .05):
            raise RuntimeError(f"{side}: pose/state changed before first submission")

    def _prepare_starting(self, sides, original, pressed, latest, latest_observations):
        """Preflight all new streams on one fresh paired snapshot before starting any."""
        sides = tuple(sides)
        if not sides or self._late(self.last_send):
            return

        def verify_clutches(stage):
            current = self._check_frame(latest())
            self.last_pressed = current.copy()
            check_selected_clutches(current, self.selected)
            if current != pressed:
                raise MotionInterrupted(f"clutch changed during {stage}")

        verify_clutches("stream preparation")
        fresh = latest_observations()
        self.lifecycle.observe(fresh)

        for peer in SIDES:
            self._check_feedback(peer, fresh[peer])

        # Validate both followers and controller references before either
        # stream begins. Never reuse a previous cycle's telemetry.
        anchors = {}
        references = {}

        for side in sides:
            q_ref, _ = reference_state(original[side], required=True)
            anchor = (original[side].q.copy(), q_ref.copy())

            self._verify_startup(side, fresh[side], anchor)
            self._check_pose(side, fresh[side], np.zeros(6))

            fresh_q_ref, tcp_ref = reference_state(
                fresh[side], required=True
            )
            self._check_pose(
                side,
                replace(fresh[side], q=fresh_q_ref, tcp=tcp_ref),
                np.zeros(6)
            )

            anchors[side] = (
                fresh[side].q.copy(),
                fresh_q_ref.copy()
            )
            references[side] = tcp_ref.copy()

        # One paired zero-motion MuJoCo validation covers both followers.
        self._check_clearance(fresh, {})

        if self._late(self.last_send):
            return

        verify_clutches("stream preparation after geometry validation")

        for peer in SIDES:
            self._check_feedback(peer, fresh[peer])

        # Recheck clutches and feedback before each backend begin.
        # No servo target is submitted during this preparation.
        for side in sides:
            verify_clutches("stream begin")

            for peer in SIDES:
                self._check_feedback(peer, fresh[peer])

            self.lifecycle.begin(side)
            self.startup_anchors[side] = anchors[side]

            st = self.state[side]
            st.target = references[side][:3].copy()
            st.previous = np.zeros(3)

    def _check_frame(self, frame):
        from dasl_rb5_sim.hardware.cb06_health import assess_leader_frame
        ok, reason = assess_leader_frame(frame)
        if not ok or np.asarray(frame.q).shape != (2, 7):
            raise RuntimeError(f"leader frame invalid: {reason}")
        age = self.clock() - frame.t_mono
        if not np.isfinite(age) or age < 0:
            raise RuntimeError("invalid leader frame timestamp")
        if age > MAX_AGE:
            raise StaleLeaderFrame(f"stale leader frame ({age*1000:.1f} ms)")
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
        self.record_last_send.pop(side, None)
        self.startup_anchors.pop(side, None)
        self.last_send.pop(side, None)
        self.last_gap.pop(side, None)
        self.last_send_pair_age.pop(side, None)
        if not self.lifecycle.active:
            self.late_cycles = 0
        st.released = not (self.lifecycle.physical and side in self.lifecycle.stopping)
        st.hand = st.goal = None
        _, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        st.target = tcp_ref[:3].copy()
        st.previous = np.zeros(3)

    def _model(self, side):
        return self.models[side] if self._cycle_models is None else self._cycle_models[side]

    def _check_pose(self, side, obs, dq, *, recovery_hold=False):
        """Keep pose checks active during stopped recovery."""

        if recovery_hold and (
            not self.lifecycle.physical
            or np.any(dq)
            or self.lifecycle.active
            or not any(
                self.latches[s].latched
                for s in self.selected
            )
        ):
            raise RuntimeError(
                "recovery margin hold requires stopped latched streams"
            )

        hold_reason = None
        st, model = self.state[side], self._model(side)
        self._check_workspace(side, obs.tcp[:3], "reported TCP")
        for f in ((0.,) if not np.any(dq) else np.linspace(0., 1., 6)):
            q = obs.q + f * dq
            error = MotionInterrupted if f > 0 and self.lifecycle.physical else RuntimeError
            # Taeuk's existing joint/singularity margins apply in both modes.
            margins = self.watch.margins(q, model)
            reason = self.watch.stop_reason(margins)

            if reason:
                joint_margin, joint = margins[3], margins[4]

                other_reason = self.watch.stop_reason(
                    (*margins[:3], float("inf"), joint)
                )

                if (
                    recovery_hold
                    and other_reason is None
                    and 0. < joint_margin
                        < self.watch.s.joint_limit_stop_deg
                ):
                    hold_reason = (
                        f"J{joint} margin={joint_margin:.6f} deg "
                        f"< {self.watch.s.joint_limit_stop_deg:g} deg"
                    )
                else:
                    raise error(f"{side}: {reason}")

            p, _ = model.tcp(q)
            if np.max(np.abs(q - st.home_q)) > self.profile.joint_travel_deg + 1e-8:
                raise error(f"{side}: outside commissioning envelope (joint travel)")
            if (self.workspace_mode == "commissioning"
                    and np.linalg.norm(p + st.bias - st.home) > self.profile.travel_mm + 1e-8):
                raise error(f"{side}: outside commissioning envelope (Cartesian radius)")
            self._check_workspace(side, p + st.bias, "sampled FK TCP", proposed=f > 0)

        return hold_reason

    def _validated_increment(self, side, obs, target, dq_ref=None):
        # A planned increment starts at the controller reference; MuJoCo
        # must instead sweep from the measured joints to the predicted end.
        q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        target = vector(target, 3)
        self._check_workspace(side, target, "proposed TCP", proposed=True)
        self._check_workspace(side, tcp_ref[:3], "reference TCP")
        if (np.linalg.norm(target - tcp_ref[:3]) > self.profile.lead_mm + 1e-8
                or np.linalg.norm(target - obs.tcp[:3]) > self.profile.lead_mm + 1e-8):
            raise (MotionInterrupted if self.lifecycle.physical else RuntimeError)(f"{side}: excessive target lead")
        if dq_ref is None:
            # The target is frozen for this cycle. Recompute only its
            # prediction from the refreshed reference, without advancing
            # the mapper, acceleration state or target a second time.
            dq_ref = self._model(side).predict(q_ref, target - tcp_ref[:3], dyaw_deg=0.0)
        dq_ref = vector(dq_ref, 6)
        over = np.flatnonzero(
            np.abs(dq_ref) > self.limits.max_dq_deg + 1e-9
        )
        if over.size:
            details = ", ".join(
                f"J{j+1}: predicted={dq_ref[j]:+.6f} deg, "
                f"cap={self.limits.max_dq_deg[j]:.6f} deg"
                for j in over
            )

            raise (
                MotionInterrupted
                if self.lifecycle.physical
                else RuntimeError
            )(
                f"{side}: excessive reference joint increment "
                f"({details}); "
                f"reference lead="
                f"{np.linalg.norm(target-tcp_ref[:3]):.3f} mm; "
                f"tracking={obs.health.tracking_error_deg:.6f} deg"
            )
        measured_increment = q_ref + dq_ref - obs.q
        if obs.q_ref is not None:
            self._check_pose(side, replace(obs, q=q_ref, tcp=tcp_ref), dq_ref)
        self._check_pose(side, obs, measured_increment)
        return measured_increment

    def _refresh_dispatch(self, original, previous, refreshed, pending, moving,
                          *, increments_out=None):
        changed = False
        for side in SIDES:
            before, after = previous[side], refreshed[side]
            self._check_feedback(side, after)
            if side in self.startup_anchors:
                self._verify_startup(side, after, self.startup_anchors[side])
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
            if increments_out is not None:
                increments_out.clear()
                increments_out.update(increments)
        return changed

    def _dispatch_pair(self, pending, validated, leader_frame):
        # All targets, RPYs and timestamps are frozen on the main thread.
        commands = {s: (pending[s].copy(), self.state[s].rpy.copy()) for s in SIDES}
        received = tuple(validated[s].received for s in SIDES)
        previous = {s: self.last_send[s] for s in SIDES}
        def submit(side, cancel):
            wall = time.perf_counter()
            def guard():
                now = self.clock()
                ages = [now-t for t in received]
                if (cancel.is_set() or not all(0 <= a <= MAX_AGE for a in ages)
                        or not 0 <= now-leader_frame.t_mono <= MAX_AGE
                        or any(now-t > self.max_gap_s for t in previous.values())):
                    raise RuntimeError("paired dispatch cancelled or timing/freshness expired")
                return now, max(ages)
            started, age = self.lifecycle.send(
                side, *commands[side], before=guard)
            return started, age, time.perf_counter()-wall
        results, errors = self.lifecycle.run_pair(submit, self.max_submission_s)
        for side, (started, age, duration) in results.items():
            self.last_gap[side] = started - previous[side]
            self.last_send[side] = started
            self.last_send_pair_age[side] = age
            self.commands += 1
            if duration > self.max_submission_s:
                errors.append(f"{side}: paired submission exceeded upstream limit")
        if errors:
            raise RuntimeError("paired dispatch failed: " + "; ".join(errors))

    def _late(self, sides):
        now = self.clock()
        return any(s in self.last_send and now - self.last_send[s] > self.max_gap_s for s in sides)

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
        self.last_motion_profile = dict(
            plan_s=0., geom_s=0., geom_calls=0,
            geom_max_dq=0., refresh_s=0., guarded=0
        )
        self.last_proposed = {}
        self.last_pressed = None
        self.last_gate = "n/a"
        self.last_dispatch_mode = "serial"
        self.clearance_status = "NOT EVALUATED"
        self._geometry_cache.clear()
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
                self._check_feedback(side, observations[side])
            if self.lifecycle.physical and self._wait_for_release(pressed, observations, latest):
                self.leader_watch.record_ok(0.)
                return
            for side in SIDES:
                if not pressed[side]:
                    self._release(side, observations[side])
            pending = {}
            increments = {}
            starting = []
            moving = set(self.lifecycle.active)
            if self.lifecycle.physical:
                moving = set(self.last_send)
                if self.lifecycle.active != moving.union(self.startup_anchors):
                    raise RuntimeError("stream state lacks startup anchor or successful submission")
                for side, anchor in self.startup_anchors.items():
                    self._verify_startup(side, observations[side], anchor)
            late = self.lifecycle.physical and self._late(moving)
            if late:
                self._count_late()
            for index, side in enumerate(SIDES):
                st, obs = self.state[side], observations[side]
                q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
                # Idle measured state still has to be valid.
                if side not in moving:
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
                    if self.lifecycle.physical:
                        starting.append(side)
                        continue
                    st.target = tcp_ref[:3].copy()
                    st.previous = np.zeros(3)
                plan_started = time.perf_counter()

                try:
                    if self.workspace_mode == "expanded":
                        candidate = bounded_expanded_candidate(
                            st.target, st.goal,
                            tcp_ref[:3], q_ref, self._model(side),
                            st.workspace, self.limits,
                            self.watch, st.previous,
                            self.profile.lead_mm,
                            EXPANDED_LOWER_MM,
                            EXPANDED_UPPER_MM
                        )
                    else:
                        candidate = plan_candidate(
                            st.target, st.goal,
                            tcp_ref[:3], q_ref, self._model(side),
                            st.workspace, self.limits,
                            self.watch, st.previous,
                            self.profile.lead_mm
                        )
                finally:
                    self.last_motion_profile["plan_s"] += (
                        time.perf_counter()-plan_started
                    )

                flags = getattr(
                    getattr(candidate, "plan", None),
                    "flags", {}
                )

                if flags.get("direct_guard", False):
                    self.last_motion_profile["guarded"] += 1
                if candidate.reason:
                    if self.lifecycle.physical and (
                        getattr(getattr(candidate, "plan", None), "stop", None) == candidate.reason
                        or candidate.reason in (
                            "Approved Cartesian lead exceeded",
                            "Approved joint lead exceeded",
                            "No bounded target on planned segment",
                            "Guarded target would exceed acceleration cap",
                            "Guarded target would exceed speed cap"
                        )
                    ):
                        raise MotionInterrupted(f"{side}: {candidate.reason}")
                    raise RuntimeError(f"{side}: {candidate.reason}")
                target, dq = vector(candidate.target, 3), vector(candidate.dq, 6)
                self.last_proposed[side] = target.copy()
                pending[side] = target
                increments[side] = self._validated_increment(side, obs, target, dq)
            if self.lifecycle.physical and not moving.issubset(pending):
                raise RuntimeError("active stream has no validated target")
            paired = (
                self.paired_dispatch and self.lifecycle.physical and not late
                and moving == set(SIDES) == set(pending)
                and not self.startup_anchors and not self.lifecycle.stopping
                and callable(getattr(self.clearance, "pair_separated", None))
            )
            if not paired:
                self._check_clearance(observations, increments)
            # Evaluate both proposals before recording either. Read the clutch
            # again to avoid dispatching after a release during planning.
            if latest is not None:
                current = self._check_frame(latest())
                self.last_pressed = current.copy()
                check_selected_clutches(current, self.selected)
                if current != pressed:
                    if self.lifecycle.physical:
                        raise MotionInterrupted("clutch changed; proposals discarded")
                    self.last_gate = "HOLD (clutch changed; proposals discarded)"
                    for side in SIDES:
                        if not current[side]:
                            self._release(side, observations[side])
                    return
            # The initial snapshot was fresh when planning started.
            # Physical proposals use the fresh paired feedback below.
            if not self.lifecycle.physical or not pending:
                for side in SIDES:
                    self._check_feedback(side, observations[side])
            if (not self.lifecycle.physical and enforce_deadline
                    and self.clock() - started > self.record_deadline_s):
                raise RuntimeError(
                    f"{self.record_deadline_s*1000:g} ms recording cycle deadline exceeded"
                )
            # Late holds must also use freshly validated feedback.
            validated = observations
            sent = set()
            if paired:
                # One final paired snapshot, before EITHER command.
                refreshed = latest_observations()
                self.lifecycle.observe(refreshed)
                started_refresh = time.perf_counter()
                try:
                    changed = self._refresh_dispatch(
                        observations, observations, refreshed, pending, moving,
                        increments_out=increments)
                    if not changed:
                        self._check_clearance(refreshed, increments)
                    # Extra conservative model check for independent progress.
                    separated = self.clearance.pair_separated(refreshed, increments)
                finally:
                    self.last_motion_profile["refresh_s"] += (
                        time.perf_counter()-started_refresh)
                validated = refreshed
                last_frame = latest()
                current = self._check_frame(last_frame)
                self.last_pressed = current.copy()
                check_selected_clutches(current, self.selected)
                if current != pressed:
                    raise MotionInterrupted("clutch changed before paired dispatch")
                for peer in SIDES:
                    self._check_feedback(peer, validated[peer])
                if separated and not self._late(moving):
                    self._dispatch_pair(pending, validated, last_frame)
                    self.last_dispatch_mode = "paired"
                    sent.update(pending)
                else:
                    self.last_dispatch_mode = "serial-fallback"
            for side in tuple(pending):
                if side not in pending or side in sent:
                    continue
                if not self.lifecycle.physical:
                    self.lifecycle.begin(side)
                if self.lifecycle.physical:
                    # Recheck freshness and clutch before EACH actual submission.
                    current = self._check_frame(latest())
                    self.last_pressed = current.copy()
                    check_selected_clutches(current, self.selected)
                    if current != pressed:
                        raise MotionInterrupted("clutch changed during physical dispatch")
                    refreshed = latest_observations()
                    self.lifecycle.observe(refreshed)
                    refresh_started = time.perf_counter()

                    try:
                        changed = self._refresh_dispatch(
                            observations, validated, refreshed,
                            pending, moving
                        )
                    finally:
                        self.last_motion_profile["refresh_s"] += (
                            time.perf_counter()-refresh_started
                        )
                    validated = refreshed
                    if changed:
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise MotionInterrupted("clutch changed during physical revalidation")
                    for peer in SIDES:
                        self._check_feedback(peer, validated[peer])
                    remaining = set(pending) - sent
                    if not late and self._late(remaining):
                        pending = self._freeze_pending(pending, moving, validated, sent)
                        late = True
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise MotionInterrupted("clutch changed during late hold validation")
                        for peer in SIDES:
                            self._check_feedback(peer, validated[peer])
                        if side not in pending:
                            continue  # Prepared arm waits for the next on-time cycle.
                target = pending[side]
                send_started = self.clock()
                if self.lifecycle.physical:
                    ages = {
                        p: send_started - validated[p].received
                        for p in SIDES
                    }
                    for peer, age in ages.items():
                        if not 0 <= age <= MAX_AGE:
                            raise RuntimeError(f"{peer}: stale controller telemetry")
                    if not late and self._late(set(pending)-sent):
                        raise MotionInterrupted("send-gap exceeded immediately before dispatch; proposals discarded")
                self.lifecycle.send(side, target, self.state[side].rpy)

                if self.record_timing_enabled:
                    now = self.clock()
                    last = self.record_last_send.get(side)
                    if last is not None:
                        gap = now - last
                        self.record_gap_count += 1
                        self.record_gap_max_s = max(self.record_gap_max_s, gap)
                        self.record_gap_misses += int(gap > self.record_deadline_s)
                    self.record_last_send[side] = now

                if self.lifecycle.physical:
                    self.last_send_pair_age[side] = max(ages.values())
                    previous_send = self.last_send.get(side)
                    if previous_send is not None:
                        self.last_gap[side] = send_started - previous_send
                    self.last_send[side] = send_started
                    self.startup_anchors.pop(side, None)
                moving.add(side)
                sent.add(side)
                self.commands += 1
                if self.lifecycle.physical and self.clock()-send_started > self.max_submission_s:
                    raise RuntimeError("physical submission exceeded configured send gap")
            if self.lifecycle.physical and not late:
                self.late_cycles = 0
            # Commit only after both records succeeded.
            for side, target in pending.items():
                st = self.state[side]
                st.previous = target - st.target
                st.target = target.copy()
            self.cycles += 1
            self.last_gate = ("SUBMITTED (joint limits and geometry checked)" if self.lifecycle.physical
                              else "ACCEPTED (geometry checked)" if self.clearance is not None
                              else "ACCEPTED (planner only)") if pending else "n/a"
            if late:
                self.last_gate = "HOLD (late send gap; unsent targets frozen and revalidated)"
            if self.lifecycle.physical and starting and not late:
                self._prepare_starting(starting, observations, pressed, latest, latest_observations)
                if not pending and self.startup_anchors:
                    self.last_gate = "HOLD (stream prepared; awaiting first validated proposal)"
            self.leader_watch.record_ok(0.)
        except StaleLeaderFrame as exc:
            if not self.lifecycle.physical:
                self.last_gate = f"REJECTED: {exc}"
                self.rejected_cycles += 1
                self.lifecycle.trip(exc)
                raise
            self.pause_stale_leader(exc, observations)
        except MotionInterrupted as exc:
            if not self.lifecycle.physical:
                self.last_gate = f"REJECTED: {exc}"
                self.rejected_cycles += 1
                self.lifecycle.trip(exc)
                raise
            self._interrupt(exc)
            self.leader_watch.record_ok(0.)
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
        self.reviewed_history = None
        self.history_acknowledged = False
        self.session_faults = {}
        self.threads = [
            threading.Thread(target=self._read, args=(s, factory, ips[s]), daemon=True)
            for s in SIDES
        ]

    def _read(self, side, factory, ip):
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06, strict_int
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
                                  tcp_ref=vector(d.tcp_ref, 6),
                                  collision_history=(strict_int(
                                      d.op_stat_self_collision, "op_stat_self_collision") >> 2) & 3)
                self._store(side, obs)
                self.stop.wait(0.005)
        except Exception as exc:
            with self.lock:
                self.errors[side] = str(exc)
        finally:
            if channel is not None:
                channel.close()

    def _store(self, side, obs):
        with self.lock:
            if self.reviewed_history is not None:
                expected = self.reviewed_history[side]
                if obs.collision_history != expected:
                    self.session_faults.setdefault(
                        side, f"collision history changed {expected} -> {obs.collision_history}")
                checked = reviewed_history_view(obs, expected)
                if not checked.health.ok:
                    self.session_faults.setdefault(
                        side, f"controller fault {checked.health.reasons}")
            self.samples[side] = obs

    def _check_review_snapshot(self, samples, expected, baseline=None):
        now = time.monotonic()
        for side in SIDES:
            obs = samples[side]
            if obs.collision_history != expected[side]:
                raise RuntimeError(f"{side}: collision history changed")
            check_observation(side, reviewed_history_view(obs, expected[side]), now)
            if obs.robot_state != 1:
                raise RuntimeError(f"{side}: controller not idle")
            if baseline is not None and max(
                np.max(np.abs(obs.q-baseline[side].q)),
                np.max(np.abs(obs.q_ref-baseline[side].q_ref)),
            ) > .05:
                raise RuntimeError(f"{side}: pose changed during collision review")

    def begin_collision_review(self, *, recording_only=False):
        """Capture the exact codes and pose while monitoring all new faults."""
        with self.lock:
            if (self.physical == recording_only
                    or self.reviewed_history is not None or self.errors):
                raise RuntimeError("collision review unavailable")
            samples = dict(self.samples)
            expected = {s: samples[s].collision_history for s in SIDES}
            self._check_review_snapshot(samples, expected)
            self.reviewed_history = expected
            return samples

    def complete_collision_review(self, baseline, *, confirmed):
        with self.lock:
            if (not confirmed or self.reviewed_history is None
                    or self.history_acknowledged or self.session_faults or self.errors):
                raise RuntimeError("collision review not confirmed or feedback changed")
            self._check_review_snapshot(self.samples, self.reviewed_history, baseline)
            self.history_acknowledged = True

    def recording_history_snapshot(self):
        """Expose retained history as advisory in a non-command session only."""
        if self.physical:
            raise RuntimeError("recording history snapshot requires recording-only mode")
        baseline = self.begin_collision_review(recording_only=True)
        self.complete_collision_review(baseline, confirmed=True)
        return self.latest()

    def start(self):
        for t in self.threads:
            t.start()

    def latest(self, wait=False, *, for_shutdown=False):
        deadline = time.monotonic() + (2.0 if wait else 0.0)
        while True:
            with self.lock:
                if self.errors:
                    raise RuntimeError(f"CB06 read failure: {self.errors}")
                if self.session_faults and not for_shutdown:
                    raise RuntimeError(f"CB06 session fault: {self.session_faults}")
                if set(self.samples) == set(SIDES):
                    if self.history_acknowledged:
                        return {s: reviewed_history_view(o, self.reviewed_history[s])
                                for s, o in self.samples.items()}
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
    clearance = HeadlessClearance(R) if physical or check_clearance or workspace == "expanded" else None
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
        gate = ("n/a" if p is None and loop.last_gate in ("ACCEPTED (planner only)", "ACCEPTED (geometry checked)", "SUBMITTED (joint limits and geometry checked)")
                else loop.last_gate)
        selection = "selected" if side in loop.selected else "monitor-only"
        if side not in loop.selected and not loop.lifecycle.fault:
            gate = "MONITOR_ONLY"
        physical = loop.lifecycle.physical
        physical_status = ("ENABLED (SDK submissions)" if physical else "DISABLED (recording only)")
        clearance = loop.clearance_status
        if physical:
            clearance += " | CONFIGURED JOINT LIMITS"
        phase = ("STOPPING" if physical and side in loop.lifecycle.stopping else
                 "WAIT_RELEASE" if loop.latches[side].latched else
                 "PREPARED" if side in loop.startup_anchors else
                 "STREAMING" if side in loop.lifecycle.active else "IDLE")
        backend = loop.lifecycle.backends.get(side)
        count = backend.counts["send"] if backend else 0
        gap = loop.last_gap.get(side)
        gap_text = "n/a" if gap is None else f"{gap*1000:.2f} ms"
        send_age = loop.last_send_pair_age.get(side)
        send_age_text = "n/a" if send_age is None else f"{send_age*1000:.1f} ms"
        timing = loop.last_motion_profile

        # Compare controller-reported and proposed in the same base frame.
        yield (f"[DIAG] arm={active} side={side} mode={loop.arm} selection={selection} clutch: {clutch} | "
               f"measured_tcp={array(None if obs is None else obs.tcp[:3])} "
               f"proposed_tcp={array(p)} | displacement_from_start={displacement} | "
               f"tracking={tracking} | gate={gate} | clearance={clearance} | "
               f"transmission={physical_status} | telemetry_age={age} "
               f"cycle={cycle_ms:.2f} ms | send_gap={gap_text} | "
               f"plan_ms={1000*timing['plan_s']:.2f} | "
               f"geom_ms={1000*timing['geom_s']:.2f} | "
               f"geom_calls={timing['geom_calls']} | "
               f"geom_max_dq={timing['geom_max_dq']:.3f} deg | "
               f"refresh_total_ms={1000*timing['refresh_s']:.2f} | "
               f"guarded={timing['guarded']} | "
               f"last_send_pair_age={send_age_text} | "
               f"dispatch={loop.last_dispatch_mode} | "
               f"late_cycles={loop.late_cycles} | records={count} | phase={phase} | "
               f"collision_history={obs.collision_history if obs is not None else 'n/a'}")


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


def stream_events(before, loop, before_sent=()):
    after = loop.lifecycle.active
    physical = loop.lifecycle.physical
    transport = "physical" if physical else "recording only"
    for side in SIDES:
        if physical:
            if side in loop.startup_anchors and side not in before:
                yield f"{side.upper()} STREAM PREPARED (no servo target sent)"
            if side in loop.last_send and side not in before_sent:
                yield f"{side.upper()} CARTESIAN STREAM START ({transport})"
        elif side in after and side not in before:
            yield f"{side.upper()} CARTESIAN STREAM START ({transport})"
        if side in before and side not in after:
            yield f"{side.upper()} HOLD ({transport}; stop requested)"


def live(profile, debug_hz=5.0, leader_port="/dev/rby1_leader_arm", *,
         arm="both", physical=False, workspace="rectangular",
         check_clearance=False, dual_send_gap_ms=None, record_timing=None,
         paired_dispatch=False):

    selected_sides(arm)
    if paired_dispatch and (not physical or arm != "both"):
        raise ValueError("paired dispatch candidate requires physical dual mode")

    if record_timing is not None and (
        physical or arm != "both" or not check_clearance
        or not isinstance(profile, ReferenceProfile)
    ):
        raise ValueError(
            "custom recording timing requires Taeuk, both arms, clearance, no transmit"
        )

    record_period, record_deadline = recording_timing(record_timing)
    if dual_send_gap_ms is not None and (not physical or arm != "both"):
        raise ValueError("dual send gap requires physical dual-arm selection")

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
    print_profile(profile, limits, physical=physical, workspace=workspace,
                  clearance=clearance is not None, settings=settings,
                  arm=arm, dual_send_gap_ms=dual_send_gap_ms,
                  record_timing=record_timing)
    print(f"Arm selection: {arm.upper()} | both followers monitored")
    loop = None
    lifecycle = None
    output = None
    worst = 0.
    record_cycles = record_nominal_misses = 0
    try:
        print(f"Opening RB-Y1 leader: {leader_port}", flush=True)
        leader.open()
        leader.start()
        first = leader.wait_first_frame(timeout_s=5.0)
        print(f"RB-Y1 connected: frame {first.seq}", flush=True)
        pair.start()
        startup = pair.latest(wait=True)
        if physical:
            review = pair.begin_collision_review()
            retained = {s: o.collision_history for s, o in review.items()
                        if o.collision_history}
            if retained:
                print(f"[DIAG] Historical CB06 collision codes: {retained}")
                print("No current fault reported in the review snapshot.")

            # This preview is for read-only preflight only.
            # The session remains unacknowledged until ARM.
            startup = {
                side: reviewed_history_view(obs, obs.collision_history)
                for side, obs in review.items()
            }
        elif any(o.collision_history for o in startup.values()):
            startup = pair.recording_history_snapshot()
            print("[DIAG] Recording-only historical CB06 collision codes: "
                  + str({s: o.collision_history for s, o in startup.items()
                         if o.collision_history}))
            print("[DIAG] Historical codes retained; current faults and "
                  "history changes still rejected. No command channels.")
        # Complete read-only preflight before opening selected command channels.
        loop = DirectLoop(settings, models, watch, limits, startup,
                          ws, hand, idle, profile=profile, arm=arm,
                          workspace=workspace, clearance=clearance,
                          record_timing=record_timing)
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
            if not confirm_physical_startup(pair, review):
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
                              workspace=workspace, clearance=clearance,
                              dual_send_gap_ms=dual_send_gap_ms)
            loop.paired_dispatch = paired_dispatch
            if paired_dispatch:
                print("Paired dispatch candidate: enabled; conservative serial fallback")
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
        from dasl_rb5_sim.inputs.leader_hardware import LeaderStaleError
        def latest_leader():
            try:
                return leader.latest()
            except LeaderStaleError as exc:
                if not physical:
                    raise
                raise StaleLeaderFrame(str(exc)) from exc

        output = DiagnosticOutput()
        next_tick = time.monotonic()
        next_status = next_tick
        while True:
            started = time.monotonic()
            before = loop.lifecycle.active.copy()
            before_sent = set(loop.last_send)
            before_interruptions = loop.interruption_count
            observations = {}
            try:
                observations = pair.latest()
                try:
                    frame = latest_leader()
                except StaleLeaderFrame as exc:
                    loop.pause_stale_leader(exc, observations)
                else:
                    loop.cycle(frame, observations, latest_leader,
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
                    if record_timing is not None:
                        elapsed = (now-started)*1000
                        worst = max(worst, elapsed)
                        record_cycles += 1
                        record_nominal_misses += int(elapsed > record_period*1000)
                    for line in diagnostic_lines(loop, observations, now,
                                                 (now-started)*1000):
                        output.offer(line)
                    output.offer(f"[DIAG] FAULT: {exc}")
                raise
            now = time.monotonic()
            elapsed = (now-started)*1000
            worst = max(worst, elapsed)

            if record_timing is not None:
                record_cycles += 1
                record_nominal_misses += int(elapsed > record_period*1000)

            for event in stream_events(before, loop, before_sent):
                output.offer(event)
            if loop.interruption_count != before_interruptions:
                output.offer(f"[DIAG] HOLD: {loop.last_interruption}; "
                             "release both clutches after confirmed idle")
            if now >= next_status:
                for line in diagnostic_lines(loop, observations, now, elapsed):
                    output.offer(line)
                next_status = now + 1.0/debug_hz
            # Never catch up missed cycles with a burst of records.
            if record_timing is None:
                next_tick = max(next_tick + PERIOD, now)
            else:
                next_tick = max(started + record_period, now)
            time.sleep(max(0., next_tick - time.monotonic()))
    except KeyboardInterrupt:
        print("Operator stopped.", flush=True)
    finally:
        original_error = sys.exc_info()[1]
        cleanup_errors = []
        if lifecycle is not None:
            try:
                lifecycle.shutdown(lambda: pair.latest(for_shutdown=True))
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
        if record_timing is not None and loop is not None:
            print(
                f"[DIAG] RECORD TIMING: "
                f"period={record_period*1000:g} ms "
                f"gap_threshold={record_deadline*1000:g} ms "
                f"cycles={record_cycles} "
                f"nominal_overruns={record_nominal_misses} "
                f"max_cycle_ms={worst:.2f} "
                f"record_gaps={loop.record_gap_count} "
                f"gaps_over_threshold={loop.record_gap_misses} "
                f"max_record_gap_ms={loop.record_gap_max_s*1000:.2f}",
                flush=True
            )
        print(f"Physical servo submissions reported successful: {submitted}", flush=True)
        if cleanup_errors and original_error is None:
            raise RuntimeError("; ".join(cleanup_errors))


# Offline integration fixtures. Actual RB5Model, Watch, Limits, and
# plan_candidate are imported; only input, workspace and transport are doubles.
class Regression(unittest.TestCase):
    def setUp(self):
        self.setup_profile(OperatingProfile())

    def setup_profile(self, profile, settings_template=None, direction="x", *, arm="both", workspace="commissioning", dual_send_gap_ms=None):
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
                max_gap_s=.03, max_late_cycles=3, max_leader_fails=3,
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
            lambda *a: None, profile=profile, arm=arm, clock=lambda: self.now, workspace=workspace,
            dual_send_gap_ms=dual_send_gap_ms)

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

    def physical_fixture(self, arm, profile=None, settings=None, *, dual_send_gap_ms=None):
        """Synthetic-only commissioning fixture; no real controller or file."""
        profile = profile or OperatingProfile()
        self.setup_profile(profile, settings, arm=arm,
                           dual_send_gap_ms=dual_send_gap_ms)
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
        self.physical_step(*clutches,.1)  # First validated submission follows startup.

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

    def test_paired_independent_progress_bound(self):
        from unittest.mock import patch
        gate = HeadlessClearance.__new__(HeadlessClearance)
        model = SimpleNamespace(
            jnt_bodyid=np.arange(1,13),
            body_parentid=np.array([0,0,1,2,3,4,5,0,7,8,9,10,11]),
            geom_bodyid=np.array([6,12]),
            geom_type=np.array([1,2]), geom_rbound=np.array([.05,.05]))
        trial = SimpleNamespace(qpos=np.zeros(12),
            geom_xpos=np.array([[1.,0.,0.],[2.,0.,0.]]),
            xanchor=np.zeros((12,3)))
        ids = dict(left=np.arange(6),right=np.arange(6,12))
        gate.scene = SimpleNamespace(model=model,
                                     data=SimpleNamespace(qpos=np.zeros(12)))
        gate.bridge = SimpleNamespace(joint_ids=ids,qpos_addresses=ids)
        gate.gate = SimpleNamespace(trial=trial,
            pairs=[(0,1,.05,False,"Inter-arm clearance")])
        gate.convert = np.radians
        mj = SimpleNamespace(mjtGeom=SimpleNamespace(mjGEOM_BOX=1,mjGEOM_MESH=2),
            mj_kinematics=lambda *a:None, mj_geomDistance=lambda *a:.25)
        inc = {side:np.array([.5,0,0,0,0,0]) for side in SIDES}
        with patch.dict(sys.modules, {"mujoco":mj}):
            self.assertTrue(gate.pair_separated(self.obs,inc))
            mj.mj_geomDistance = lambda *a:.051
            self.assertFalse(gate.pair_separated(self.obs,inc))
            mj.mj_geomDistance = lambda *a:.25
            model.geom_type[0] = 999
            self.assertFalse(gate.pair_separated(self.obs,inc))

    def test_paired_fresh_snapshot_and_serial_fallback(self):
        for separated in (True, False):
            with self.subTest(separated=separated):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                calls, reads = [], []
                self.loop.max_gap_s = .050
                self.loop.paired_dispatch = True
                self.loop.clearance = SimpleNamespace(
                    validate=lambda obs, inc: calls.append((obs, inc)),
                    pair_separated=lambda *a: separated)
                # Barrier proves that both workers can enter their SDK
                # call before either returns; only for mock transports.
                if separated:
                    barrier = threading.Barrier(2, timeout=.5)
                    for b in lc.backends.values():
                        original = b.send_servo
                        def send(xyz, rpy, original=original):
                            barrier.wait()
                            original(xyz, rpy)
                        b.send_servo = send
                n = self.loop.commands
                try:
                    self.loop.cycle(frame, old, latest=lambda: frame,
                        latest_observations=lambda: reads.append(1) or fresh)
                    self.assertEqual(self.loop.commands, n+2)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(len(reads), 1 if separated else 3)
                    self.assertEqual(self.loop.last_dispatch_mode,
                                     "paired" if separated else "serial-fallback")
                    self.assertIs(calls[0][0], fresh)
                finally:
                    lc.trip("mock test complete")
                    self.assertTrue(all(b.stop_event.wait(1.) for b in lc.backends.values()))

    def test_paired_revalidation_rejects_stale_and_released(self):
        for mode in ("stale", "clutch", "clearance"):
            with self.subTest(mode=mode):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                self.loop.paired_dispatch = True
                n = self.loop.commands
                def validate(obs, inc):
                    if mode == "clearance":
                        raise RuntimeError("mock clearance rejected")
                def separation(*args):
                    if mode == "stale":
                        self.now += MAX_AGE+.001
                    return True
                self.loop.clearance = SimpleNamespace(validate=validate,
                                                       pair_separated=separation)
                reads = []
                def leader():
                    reads.append(1)
                    if mode == "clutch" and len(reads)>1:
                        return self.frame(False, True, .2)
                    return SimpleNamespace(**{**vars(frame), "t_mono": self.now})
                try:
                    if mode == "clutch":
                        self.loop.cycle(frame, old, latest=leader,
                                        latest_observations=lambda:fresh)
                        self.assertIn("HOLD", self.loop.last_gate)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "stale|clearance"):
                            self.loop.cycle(frame, old, latest=leader,
                                            latest_observations=lambda:fresh)
                    self.assertEqual(self.loop.commands, n)
                finally:
                    lc.trip("mock test complete")
                    self.assertTrue(all(b.stop_event.wait(1.) for b in lc.backends.values()))

    def test_paired_hung_submission_stops_peer_without_channel_race(self):
        lc, old, fresh, frame = self.moving_samples("both", "right")
        self.loop.paired_dispatch = True
        self.loop.max_gap_s = .050
        self.loop.clearance = SimpleNamespace(validate=lambda *a:None,
                                              pair_separated=lambda *a:True)
        blocked, unblock = threading.Event(), threading.Event()
        left, right = lc.backends["left"], lc.backends["right"]
        def slow(*args):
            blocked.set()
            unblock.wait(2.)
        left.send_servo = slow
        try:
            with self.assertRaisesRegex(RuntimeError, "paired dispatch failed"):
                self.loop.cycle(frame, old, latest=lambda:frame,
                                latest_observations=lambda:fresh)
            self.assertTrue(blocked.is_set())
            self.assertTrue(right.stop_event.wait(1.))
            self.assertFalse(left.stop_event.is_set())
            self.assertTrue(lc.fault)
        finally:
            unblock.set()
            self.assertTrue(left.stop_event.wait(1.))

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

    def test_dual_gap_override_is_explicit_and_bounded(self):
        cfg = reference_fixture_settings()
        for arm in ("left", "right", "both"):
            self.assertEqual(configured_send_gap(cfg, arm), .030)
        self.assertEqual(configured_send_gap(cfg, "both", 60), .060)
        self.assertEqual(cfg.safety.max_gap_s, .030)
        for arm in SIDES:
            with self.assertRaisesRegex(ValueError, "requires --arm both"):
                configured_send_gap(cfg, arm, 60)
        for invalid in (float("nan"), float("inf"), -1, 29, 60.1):
            with self.assertRaises(ValueError):
                configured_send_gap(cfg, "both", invalid)

    def test_dual_gap_accepts_45ms_and_stops_after_three_late_cycles(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        self.assertEqual(self.loop.max_submission_s, .030)
        self.advance_feedback_clock(.045)
        count = self.loop.commands
        self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count+2)
        self.assertEqual(self.loop.late_cycles, 0)
        for _ in range(2):
            self.advance_feedback_clock(.061)
            self.physical_step(True, True, .3)
        count = self.loop.commands
        self.advance_feedback_clock(.061)
        with self.assertRaisesRegex(RuntimeError, "3 consecutive late send-gap cycles"):
            self.physical_step(True, True, .4)
        self.assertEqual(self.loop.commands, count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_expired_planning_snapshot_requires_fresh_revalidated_pair(self):
        modes = (
            "fresh",
            "stale",
            "collision",
            "expires_during_validation",
            "stale_peer_send",
        )

        for mode in modes:
            with self.subTest(mode=mode):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                self.loop.max_gap_s = .060
                n = self.loop.commands
                calls = []
                reads = 0

                def validate(obs, increments):
                    calls.append((obs, tuple(increments)))
                    if obs is old:
                        self.now += .046
                    elif mode == "collision":
                        raise RuntimeError("mock fresh-pair collision")
                    elif mode == "expires_during_validation":
                        self.now += MAX_AGE + .001

                def reread():
                    nonlocal reads
                    reads += 1
                    if mode == "stale" or (
                        mode == "stale_peer_send" and reads == 2
                    ):
                        return old
                    return {
                        side: replace(o, received=self.now)
                        for side, o in fresh.items()
                    }

                def clutch():
                    return SimpleNamespace(
                        **{**vars(frame), "t_mono": self.now}
                    )

                self.loop.clearance = SimpleNamespace(validate=validate)

                if mode == "fresh":
                    self.loop.cycle(
                        frame, old,
                        latest=clutch,
                        latest_observations=reread,
                    )
                    self.assertEqual(self.loop.commands, n + 2)
                    self.assertEqual(reads, 2)
                    self.assertEqual(set(calls[-1][1]), set(SIDES))
                    self.assertIsNot(calls[-1][0], old)
                    self.assertIsNone(lc.fault)
                    self.assertEqual(self.loop.late_cycles, 0)

                    for line in diagnostic_lines(
                        self.loop, old, self.now, 46.
                    ):
                        self.assertIn("telemetry_age=52.0 ms", line)
                        self.assertIn("last_send_pair_age=0.0 ms", line)
                else:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "stale controller telemetry|fresh-pair collision"
                    ):
                        self.loop.cycle(
                            frame, old,
                            latest=clutch,
                            latest_observations=reread,
                        )

                    self.assertEqual(
                        self.loop.commands,
                        n + (mode == "stale_peer_send")
                    )
                    self.assertIsNotNone(lc.fault)

                lc.trip("test complete")
                self.assertTrue(all(
                    b.stop_event.wait(1.)
                    for b in self.mock_backends.values()
                ))

    def test_dual_override_preserves_submission_limit(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        send = self.mock_backends["left"].send_servo
        def delayed_send(xyz, rpy):
            send(xyz, rpy)
            self.now += .031
        self.mock_backends["left"].send_servo = delayed_send
        count = self.mock_backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError, "submission exceeded configured send gap"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.mock_backends["right"].counts["send"], count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_dual_override_does_not_extend_telemetry_freshness(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        count = self.loop.commands
        self.obs["right"] = replace(self.obs["right"], received=self.now-.051)
        with self.assertRaisesRegex(RuntimeError, "stale controller telemetry"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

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
        self.loop.cycle(frame,old,latest=lambda:next(frames),latest_observations=lambda:fresh)
        self.assertIn("clutch changed during physical revalidation", self.loop.last_gate)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def confirm_mock_stops(self):
        lc = self.loop.lifecycle
        acks = [st.future.result(timeout=1.) for st in lc.stopping.values()]
        for dt in (.005,.010):
            self.now = max([self.now,*acks]) + dt
            self.obs = {s:replace(o,received=self.now,robot_state=1)
                        for s,o in self.obs.items()}
            lc.observe(self.obs)
        self.assertFalse(lc.stopping)

    def test_dual_slow_startup_has_no_first_cycle_servo_send(self):
        lc = self.physical_fixture("both")
        self.physical_step()
        self.physical_step(True,True)
        self.physical_step(True,True)
        begin = self.mock_backends["right"].begin_streaming
        def delay():
            begin()
            self.now += .031
        self.mock_backends["right"].begin_streaming = delay
        self.physical_step(True,True,.1)
        self.assertEqual(set(self.loop.startup_anchors),set(SIDES))
        self.assertEqual(self.loop.commands,0)
        self.assertEqual(self.loop.last_send,{})
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,2)
        self.assertFalse(self.loop.startup_anchors)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_staggered_start_prepares_peer_only_after_due_send(self):
        lc = self.physical_fixture("both")
        self.activate_physical("left")
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.1)
        count = self.mock_backends["left"].counts["send"]
        begin = self.mock_backends["right"].begin_streaming
        def delay():
            self.assertGreater(self.mock_backends["left"].counts["send"],count)
            begin()
            self.now += .031
        self.mock_backends["right"].begin_streaming = delay
        self.physical_step(True,True,.2)
        self.assertIn("right",self.loop.startup_anchors)
        self.assertEqual(self.mock_backends["right"].counts["send"],0)
        self.advance_feedback_clock(.001)
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertEqual(self.mock_backends["right"].counts["send"],0)
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.4)
        self.assertEqual(self.mock_backends["right"].counts["send"],1)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_first_submission_refuses_unexpected_prepared_pose_drift(self):
        lc = self.physical_fixture("right")
        self.physical_step()
        self.physical_step(False,True)
        self.physical_step(False,True)
        self.physical_step(False,True,.1)
        self.assertEqual(self.loop.commands,0)
        self.obs["right"] = replace(self.obs["right"],q=self.obs["right"].q+.06)
        with self.assertRaisesRegex(RuntimeError,"pose/state changed before first"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,0)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_tracking_policy_active_idle_and_prepared(self):
        lc = self.physical_fixture("both")
        self.activate_physical("left")
        left = replace(self.obs["left"],health=replace(
            self.obs["left"].health,tracking_error_deg=.3))
        right = replace(self.obs["right"],health=replace(
            self.obs["right"].health,tracking_error_deg=.3))
        self.loop._check_feedback("left",left)
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.300 deg > 0.1 deg"):
            self.loop._check_feedback("right",right)
        excessive = replace(left,health=replace(left.health,tracking_error_deg=.501))
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.501 deg > 0.5 deg"):
            self.loop._check_feedback("left",excessive)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertIn("right",self.loop.startup_anchors)
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.300 deg > 0.1 deg"):
            self.loop._check_feedback("right",right)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_rejected_proposal_stops_and_latches_until_fresh_release(self):
        from unittest.mock import patch
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        count = self.loop.commands
        reason = "predicted J3 9.9 deg from its limit < 10.0 deg"
        denied = SimpleNamespace(reason=reason,plan=SimpleNamespace(stop=reason))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=denied):
            self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))
        self.confirm_mock_stops()
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.commands,count)
        self.physical_step(False,True,.3)
        self.assertTrue(self.loop.latches["left"].latched)
        self.physical_step(False,False)
        self.assertFalse(any(self.loop.latches[s].latched for s in SIDES))
        self.physical_step(True,True)
        self.physical_step(True,True)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count+2)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_joint_margin_holds_recovery_until_valid_feedback_and_release(self):
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot

        lc = self.physical_fixture("both")
        self.activate_physical("both")

        count = self.loop.commands

        self.loop._interrupt("mock rejected proposal")
        self.confirm_mock_stops()

        old = self.obs["left"]

        # Synthetic fixture only: emulate a reference just inside
        # Taeuk's stop margin without changing real configuration.
        caps = list(self.loop.watch.s.joint_limit_deg)
        caps[5] = abs(old.q[5]) + 10.01
        self.loop.watch.s.joint_limit_deg = caps

        qr = old.q_ref.copy()
        qr[5] += np.copysign(.02, qr[5])

        pr, rr = self.models["left"].tcp(qr)

        self.obs["left"] = replace(
            old,
            q_ref=qr,
            tcp_ref=np.r_[pr, zyx_from_rot(rr)]
        )

        for held in (False, True, False):

            self.advance_feedback_clock(.01)
            self.physical_step(held, held)

            self.assertEqual(self.loop.commands, count)
            self.assertIsNone(lc.fault)
            self.assertFalse(lc.active)

            self.assertTrue(all(
                self.loop.latches[s].latched
                for s in SIDES
            ))

            self.assertIn(
                "left reference: J6 margin=",
                self.loop.last_gate
            )

            self.assertEqual(
                self.loop.clearance_status,
                "CHECKED (sampled model)"
            )

        # Safe reference restored; held clutches must not restart motion.
        self.obs["left"] = replace(old, received=self.now)

        self.advance_feedback_clock(.01)
        self.physical_step(True, True)

        self.assertTrue(all(
            self.loop.latches[s].latched for s in SIDES
        ))

        self.physical_step(False, False)

        self.assertFalse(any(
            self.loop.latches[s].latched for s in SIDES
        ))

        self.assertEqual(self.loop.commands, count)

    def test_recovery_margin_still_enforces_hard_limits_and_clearance(self):

        for hard in (False, True):

            with self.subTest(hard_limit=hard):

                lc = self.physical_fixture("both")
                self.activate_physical("both")

                count = self.loop.commands

                self.loop._interrupt("mock rejected proposal")
                self.confirm_mock_stops()

                caps = list(self.loop.watch.s.joint_limit_deg)

                caps[5] = (
                    abs(self.obs["left"].q[5])
                    + (-.01 if hard else 9.99)
                )

                self.loop.watch.s.joint_limit_deg = caps

                if not hard:
                    def reject(obs, inc):
                        raise RuntimeError(
                            "mock collision during recovery"
                        )

                    self.loop.clearance = SimpleNamespace(
                        validate=reject
                    )

                with self.assertRaisesRegex(
                    RuntimeError,
                    "predicted J6|mock collision during recovery"
                ):
                    self.physical_step(False, False)

                self.assertEqual(self.loop.commands, count)
                self.assertIsNotNone(lc.fault)
                self.assertFalse(lc.active)

    def test_sampled_joint_travel_proposal_is_recoverable(self):
        from unittest.mock import patch
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.loop.profile = replace(self.loop.profile,joint_travel_deg=.01)
        count = self.loop.commands
        candidate = SimpleNamespace(reason=None,plan=None,
            target=self.obs["left"].tcp[:3].copy(),
            dq=np.array([.05,0.,0.,0.,0.,0.]))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=candidate):
            self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count)
        self.assertIn("outside commissioning envelope (joint travel)",self.loop.last_gate)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_clutch_change_after_first_submission_stops_pair(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        frame = self.frame(True,True,.2)
        released = self.frame(True,False,.2)
        frames = iter((frame,frame,released))
        n = self.loop.commands
        self.loop.cycle(frame,self.obs,latest=lambda:next(frames),latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n+1)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))

    def test_stale_leader_pauses_and_requires_new_clutch_press(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        self.advance_feedback_clock(.057)
        frame = self.frame(True,True,.2)
        frame.t_mono -= .057
        self.loop.cycle(frame,self.obs,latest=lambda:frame,latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNone(lc.fault)
        self.assertEqual(self.loop.leader_watch.failures,1)
        self.confirm_mock_stops()
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.leader_watch.failures,0)
        self.assertEqual(self.loop.commands,n)
        self.physical_step(False,False)
        self.assertFalse(any(self.loop.latches[s].latched for s in SIDES))
        self.physical_step(True,True)
        self.physical_step(True,True)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,n+2)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_three_consecutive_stale_leader_cycles_latch_fault(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        for i in range(2):
            self.advance_feedback_clock(.020)
            self.loop.pause_stale_leader("mock stale frame",self.obs)
            self.assertEqual(self.loop.leader_watch.failures,i+1)
        self.advance_feedback_clock(.020)
        with self.assertRaisesRegex(RuntimeError,"3 consecutive telemetry failures"):
            self.loop.pause_stale_leader("mock stale frame",self.obs)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_stale_reread_after_partial_dispatch_blocks_peer(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        frame = self.frame(True,True,.2)
        n = self.loop.commands
        calls = 0
        def latest():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise StaleLeaderFrame("mock 57 ms stale reread")
            return frame
        self.loop.cycle(frame,self.obs,latest=latest,latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n+1)
        self.assertEqual(self.loop.leader_watch.failures,1)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_recovery_stop_failure_remains_latched(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        def failed_stop():
            raise RuntimeError("mock stop failed")
        self.mock_backends["left"].request_stop = failed_stop
        # The background stop may fail before this cycle polls it, or on
        # the next cycle. Either way there must be a latched failure.
        try:
            self.loop.pause_stale_leader("mock stale frame",self.obs)
        except RuntimeError as exc:
            self.assertIn("STOP NOT CONFIRMED",str(exc))
        else:
            with self.assertRaisesRegex(RuntimeError,"mock stop failed"):
                lc.stopping["left"].future.result(timeout=1.)
            self.advance_feedback_clock(.005)
            with self.assertRaisesRegex(RuntimeError,"STOP NOT CONFIRMED"):
                self.physical_step(False,False)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_actual_pose_violation_not_a_recoverable_proposal(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        self.loop.profile = replace(self.loop.profile,joint_travel_deg=.01)
        self.obs["left"] = replace(self.obs["left"],q=self.obs["left"].q+np.array([.02,0,0,0,0,0]))
        # Released clutch takes the zero-motion measured-pose path.
        with self.assertRaisesRegex(RuntimeError,"outside commissioning envelope"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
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
            eval=lambda rc,cmd,**kw: events.append((cmd,kw)) or result,
            enable_waiting_ack=lambda *a: events.append(("ack",{})) or True)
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
        self.assertEqual([event for event,_ in events],
                         ["begin","servo","task stop","ack","stop"])
        self.assertEqual(events[-1][1]["timeout"],.5)
        self.assertFalse(backend._ack_disabled_possible)
        # When ACK mode was never disabled, no restoration is necessary.
        backend.request_stop()
        self.assertEqual([event for event,_ in events[-2:]], ["stop","stop"])
        self.assertEqual(backend.counts["stop"],2)

        # Simulate the native handshake failing after a stop submission.
        backend.begin_streaming()
        robot.enable_waiting_ack = lambda *a: events.append(("ack_failed",{})) or False
        with self.assertRaisesRegex(RuntimeError,"ACK restoration failed"):
            backend.request_stop()
        self.assertEqual([event for event,_ in events[-2:]],
                         ["task stop","ack_failed"])
        self.assertEqual(backend.counts["stop"],2)
        self.assertTrue(backend._ack_disabled_possible)
        robot.enable_waiting_ack = lambda *a: True
        robot.eval = lambda *a,**kw: failure
        with self.assertRaisesRegex(RuntimeError,"initial task_stop submission"):
            backend.request_stop()
        self.assertEqual(backend.counts["stop"],2)
        robot.eval = lambda *a,**kw: result
        robot.move_servo_l=lambda *a,**kw:failure
        robot.task_stop=lambda *a,**kw:failure
        with self.assertRaisesRegex(RuntimeError,"servo submission"):
            backend.send_servo(np.zeros(3),np.zeros(3))
        with self.assertRaisesRegex(RuntimeError,"task_stop"):
            backend.request_stop()

    def test_blocked_ack_restoration_does_not_confirm_stop(self):
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        lc = self.physical_fixture("both")
        requested = threading.Event()
        waiting = threading.Event()
        unblock = threading.Event()
        result = SimpleNamespace(type=lambda: "success")

        def submit(rc, command, **kw):
            self.assertEqual(command, "task stop")
            requested.set()
            return result

        def restore(rc):
            waiting.set()
            return unblock.wait(2.)

        robot = SimpleNamespace(eval=submit, enable_waiting_ack=restore,
                                 task_stop=lambda *a, **kw: result)
        rb5 = SimpleNamespace(
            rb=SimpleNamespace(ReturnType=SimpleNamespace(Success="success")),
            robot=robot, rc=object(),
            tcp_offset=lambda: (verified_offset("left"), 0.),
            begin_streaming=lambda: None, check_errors=lambda: None)
        left = PhysicalBackend(rb5, "left")
        lc.backends["left"] = left
        lc.begin("left")
        lc.begin("right")
        try:
            lc.trip("mock emergency")
            self.assertTrue(waiting.wait(1.))
            self.assertTrue(requested.is_set())
            self.assertTrue(lc.backends["right"].stop_event.wait(1.))
            self.assertEqual(left.counts["stop"], 0)
            self.assertFalse(lc.stopping["left"].future.done())
            self.now += 3.1
            with self.assertRaisesRegex(RuntimeError, "STOP NOT CONFIRMED"):
                lc.observe(self.obs)
            self.assertIn("ack=pending", lc.stop_errors["left"])
            with self.assertRaisesRegex(RuntimeError, "stream not permitted"):
                lc.begin("left")
        finally:
            unblock.set()
            lc.stopping["left"].future.result(timeout=1.)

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
        with self.assertRaisesRegex(RuntimeError, "controller fault"):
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

    def test_expanded_workspace_is_explicit_and_bounded(self):
        cfg = reference_fixture_settings()
        self.assertFalse(reference_profile(cfg, SimpleNamespace()).expanded_workspace)
        for invalid in (30, 45, 60):
            with self.assertRaises(ValueError):
                reference_profile(cfg, SimpleNamespace(joint_travel_deg=invalid))
        with self.assertRaisesRegex(ValueError, "requires explicit"):
            reference_profile(cfg, SimpleNamespace(workspace="expanded"))
        for cap in (30, 45, 60):
            profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=cap))
            self.assertTrue(profile.expanded_workspace)
            self.assertEqual(profile.joint_travel_deg, cap)
            self.assertEqual(profile.speed_mm_s, cfg.mapping.speed_mm_s)
            self.assertEqual(profile.joint_caps_deg_s, (75.,60.,60.,60.,60.,60.))
        for cap in (61, float("nan"), -1):
            with self.assertRaises(ValueError):
                reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=cap))

    def test_expanded_workspace_asymmetric_world_bounds(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        for side in SIDES:
            rotation = (np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
                        if side == "left" else np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]]))
            origin = self.obs[side].tcp[:3]
            box = workspace_factory({side:rotation}, profile, "expanded")(side,origin)
            self.assertEqual(EXPANDED_LOWER_MM, (-1650., -1300., -50.))
            self.assertEqual(EXPANDED_UPPER_MM, (1650., 150., 2550.))
            for raw,expected in [([1800,200,2700], EXPANDED_UPPER_MM),
                                 ([-1800,-1500,-1200], EXPANDED_LOWER_MM),
                                 ([200,100,700],[200,100,700]),
                                 ([1500,-1000,2000],[1500,-1000,2000]),
                                 ([0,0,2300],[0,0,2300]),
                                 ([0,0,2550],[0,0,2550]),
                                 ([0,0,2600],[0,0,2550]),
                                 ([0,-1250,0],[0,-1250,0]),
                                 ([0,200,0],[0,150,0]),
                                 ([0,0,-100],[0,0,-50])]:
                p = origin+rotation.T@np.array(raw,dtype=float)
                np.testing.assert_allclose(box.world_offset(box.clamp(p)), expected, atol=1e-8)
        with self.assertRaises(ValueError):
            workspace_factory({}, OperatingProfile(), "expanded")
        with self.assertRaisesRegex(ValueError, "spherical cap"):
            workspace_from_args(SimpleNamespace(workspace="expanded", travel_mm=25.), {})

    def test_expanded_workspace_requires_matching_profile_and_clearance(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        lim = configured_limits(cfg,profile)
        rotations = {s: np.eye(3) for s in SIDES}
        factory = workspace_factory(rotations,profile,"expanded")
        with self.assertRaisesRegex(RuntimeError,"requires MuJoCo clearance"):
            DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                       factory,None,None,profile=profile,workspace="expanded",clock=lambda:self.now)
        with self.assertRaisesRegex(ValueError,"profile/workspace"):
            DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                       factory,None,None,profile=profile,workspace="rectangular",clock=lambda:self.now)

    def test_expanded_workspace_preserves_actual_pose_and_clearance_checks(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        lim = configured_limits(cfg,profile)
        rotations = {s: np.eye(3) for s in SIDES}
        factory = workspace_factory(rotations,profile,"expanded")
        calls = []
        guard = SimpleNamespace(validate=lambda obs,inc:calls.append(inc))
        loop = DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                          factory,None,None,profile=profile,workspace="expanded",
                          clock=lambda:self.now,clearance=guard)
        self.assertEqual(len(calls),1)
        def reject(obs,inc):
            raise RuntimeError("Inter-arm clearance: mocked")
        guard.validate = reject
        with self.assertRaisesRegex(RuntimeError, "Inter-arm clearance"):
            loop._check_clearance(self.obs,{})
        self.assertEqual(loop.clearance_status,"REJECTED")
        self.assertEqual(loop.commands,0)

    def _history_fixture(self):
        from dasl_rb5_sim.hardware.cb06_health import CB06Health
        pair = ReadOnlyPair(None, {s: "" for s in SIDES}, physical=True)
        now = time.monotonic()
        clean = CB06Health(True, True, 0., ())
        for s in SIDES:
            obs = replace(self.obs[s], received=now, q_ref=self.obs[s].q.copy(),
                          health=clean)
            pair._store(s, obs)
        right = pair.samples["right"]
        old = replace(right, collision_history=1,
                      health=CB06Health(False, True, 0., ("previous out-collision state 1",)))
        pair._store("right", old)
        return pair, old

    def test_recording_history_snapshot_is_read_only_and_monitored(self):
        physical, _ = self._history_fixture()
        with self.assertRaisesRegex(RuntimeError, "recording-only"):
            physical.recording_history_snapshot()

        for event in ("history changed", "self-collision reported"):
            pair, old = self._history_fixture()
            pair.physical = False
            snapshot = pair.recording_history_snapshot()
            self.assertTrue(snapshot["right"].health.ok)
            self.assertEqual(snapshot["right"].collision_history, 1)
            self.assertFalse(pair.samples["right"].health.ok)
            if event == "history changed":
                bad = replace(old, collision_history=2,
                    health=replace(old.health,
                                   reasons=("previous out-collision state 2",)))
            else:
                bad = replace(old, health=replace(old.health,
                    reasons=old.health.reasons + ("self-collision reported",)))
            pair._store("right", bad)
            pair._store("right", old)
            with self.assertRaisesRegex(RuntimeError, event):
                pair.latest()

        pair, old = self._history_fixture()
        pair.physical = False
        pair._store("right", replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("out-collision reported",))))
        with self.assertRaisesRegex(RuntimeError, "out-collision reported"):
            pair.recording_history_snapshot()
        self.assertFalse(pair.history_acknowledged)

    def test_collision_history_requires_session_review(self):
        pair, old = self._history_fixture()
        self.assertFalse(pair.latest()["right"].health.ok)
        baseline = pair.begin_collision_review()
        self.assertFalse(pair.latest()["right"].health.ok)
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            pair.complete_collision_review(baseline, confirmed=False)
        pair.complete_collision_review(baseline, confirmed=True)
        self.assertTrue(pair.latest()["right"].health.ok)
        self.assertEqual(pair.latest()["right"].collision_history, 1)
        self.assertFalse(pair.samples["right"].health.ok)

    def test_single_arming_prompt_defers_collision_acknowledgement(self):
        pair, old = self._history_fixture()
        review = pair.begin_collision_review()

        preview = reviewed_history_view(old, old.collision_history)

        self.assertTrue(preview.health.ok)
        self.assertFalse(pair.history_acknowledged)
        self.assertFalse(pair.latest()["right"].health.ok)

        prompts = []

        def decline(prompt):
            prompts.append(prompt)
            return "CANCEL"

        self.assertFalse(
            confirm_physical_startup(pair, review, ask=decline)
        )

        self.assertEqual(len(prompts), 1)
        self.assertFalse(pair.history_acknowledged)

        def accept(prompt):
            prompts.append(prompt)
            self.assertFalse(pair.history_acknowledged)
            return "ARM"

        self.assertTrue(
            confirm_physical_startup(pair, review, ask=accept)
        )

        self.assertEqual(len(prompts), 2)
        self.assertTrue(pair.history_acknowledged)
        self.assertTrue(pair.latest()["right"].health.ok)

    def test_single_arming_prompt_rejects_changed_history(self):
        pair, old = self._history_fixture()
        review = pair.begin_collision_review()

        def accept_with_changed_history(prompt):
            changed = replace(
                old,
                collision_history=2,
                health=replace(
                    old.health,
                    reasons=("previous out-collision state 2",)
                )
            )
            pair._store("right", changed)
            return "ARM"

        with self.assertRaisesRegex(RuntimeError, "feedback changed"):
            confirm_physical_startup(
                pair, review,
                ask=accept_with_changed_history
            )

        self.assertFalse(pair.history_acknowledged)

    def test_collision_history_cannot_mask_current_fault(self):
        pair, old = self._history_fixture()
        live_fault = replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("out-collision reported",)))
        pair._store("right", live_fault)
        with self.assertRaisesRegex(RuntimeError, "out-collision reported"):
            pair.begin_collision_review()

    def test_collision_history_same_code_current_event_latches(self):
        pair, old = self._history_fixture()
        pair.complete_collision_review(pair.begin_collision_review(), confirmed=True)
        live_fault = replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("self-collision reported",)))
        pair._store("right", live_fault)
        self.assertFalse(pair.latest(for_shutdown=True)["right"].health.ok)
        pair._store("right", old)
        with self.assertRaisesRegex(RuntimeError, "self-collision reported"):
            pair.latest()
        self.assertTrue(pair.latest(for_shutdown=True)["right"].health.ok)

    def test_collision_history_changed_during_review_blocks_arming(self):
        pair, old = self._history_fixture()
        baseline = pair.begin_collision_review()
        changed = replace(old, collision_history=2,
            health=replace(old.health, reasons=("previous out-collision state 2",)))
        pair._store("right", changed)
        pair._store("right", old)
        with self.assertRaisesRegex(RuntimeError, "feedback changed"):
            pair.complete_collision_review(baseline, confirmed=True)

    def test_collision_history_changed_after_review_latches(self):
        pair, old = self._history_fixture()
        pair.complete_collision_review(pair.begin_collision_review(), confirmed=True)
        changed = replace(old, collision_history=3,
            health=replace(old.health, reasons=("previous out-collision state 3",)))
        pair._store("right", changed)
        with self.assertRaisesRegex(RuntimeError, "history changed"):
            pair.latest()
        self.assertFalse(pair.latest(for_shutdown=True)["right"].health.ok)

    def test_workspace_fault_reports_world_axis_and_excess(self):
        self.setup_profile(OperatingProfile(), workspace="rectangular")
        st = self.loop.state["left"]
        outside = st.home + st.workspace.R.T @ np.array([0., 150.02, 0.])
        with self.assertRaisesRegex(RuntimeError, r"outside DASL workspace.*world XYZ=.*excess="):
            self.loop._check_workspace("left", outside, "reference TCP")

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
            max_gap_s=.03, max_late_cycles=3, max_leader_fails=3,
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
    # Integrated candidate with the real installed collision model but only
    # synthetic feedback and mock transports. Never open physical devices.
    cfg = upstream_settings(root)
    fixture = Regression()
    life = fixture.physical_fixture(
        "both", reference_profile(cfg, SimpleNamespace()), cfg,
        dual_send_gap_ms=50)
    fixture.loop.clearance = guard
    times, modes = [], []
    try:
        fixture.activate_physical("both")
        fixture.loop.paired_dispatch = True
        n = fixture.loop.commands
        for i in range(30):
            fixture.advance_feedback_clock(PERIOD)
            start = time.perf_counter()
            fixture.physical_step(True, True, .10+.05*np.sin(i*.12))
            times.append((time.perf_counter()-start)*1000)
            modes.append(fixture.loop.last_dispatch_mode)
            if modes[-1] == "paired" and fixture.loop.last_motion_profile["geom_calls"] != 1:
                raise RuntimeError("paired path repeated geometry validation")
            # Ideal model feedback only (not a dynamic or physical simulation).
            from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
            for side in SIDES:
                o = fixture.obs[side]
                dq = fixture.models[side].predict(
                    o.q_ref, fixture.loop.state[side].target-o.tcp_ref[:3], dyaw_deg=0.)
                q = o.q_ref+dq
                xyz, rot = fixture.models[side].tcp(q)
                tcp = np.r_[xyz,zyx_from_rot(rot)]
                fixture.obs[side] = replace(o,q=q,q_ref=q.copy(),tcp=tcp,tcp_ref=tcp.copy())
        if (fixture.loop.commands-n != 60 or "paired" not in modes
                or life.fault or max(times) >= 50.):
            raise RuntimeError("paired geometry integration needs review")
        print(f"Paired integration: {modes.count('paired')}/30 paired cycles; "
              f"p95={np.percentile(times,95):.3f} ms max={max(times):.3f} ms")
    finally:
        life.trip("offline integrated geometry test complete")
        for backend in life.backends.values():
            if not backend.stop_event.wait(1.):
                raise RuntimeError("mock stop not observed")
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
    parser.add_argument("--workspace", choices=("rectangular","commissioning","expanded"),
                        help="rectangular default, commissioning radius, or explicit asymmetric expanded candidate")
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
    parser.add_argument("--joint-travel-deg", "--joint-travel", type=float,
                        help="relative joint envelope (max 20 normally, up to 60 only with expanded workspace)")
    parser.add_argument("--lead-mm", "--lead", type=float, help="target lead ceiling")
    parser.add_argument("--debug-hz", type=float, default=5., help="status frequency, 0 < Hz <= 5")
    parser.add_argument("--dual-send-gap-ms", type=float,
                        help="explicit dual-arm commissioning candidate, up to 60 ms; upstream default unchanged")
    parser.add_argument("--paired-dispatch", action="store_true",
                        help="opt-in dual dispatch candidate with serial fallback")
    parser.add_argument("--benchmark-speeds", type=float, nargs=5, metavar="MM_S",
                        help="five distinct speed caps; default 20/40/60/80/100%% of --speed")
    parser.add_argument("--benchmark-cycles", type=int, default=100,
                        help="cycles per profile, 20 to 5000 (default 100)")
    parser.add_argument(
        "--record-timing-ms", nargs=2, type=float,
        metavar=("PERIOD", "GAP"),
        help="recording-only dual-arm timing with clearance"
    )

    args = parser.parse_args()

    if args.record_timing_ms is not None:
        if (args.transmit or args.regression or args.geometry_regression
                or args.benchmark or not args.check_clearance
                or args.profile != "taeuk"):
            parser.error(
                "--record-timing-ms requires recording-only Taeuk with --check-clearance"
            )
        try:
            if arm_from_args(args) != "both":
                raise ValueError("--record-timing-ms requires --arm both")
            recording_timing(args.record_timing_ms)
        except ValueError as exc:
            parser.error(str(exc))

    if args.paired_dispatch:
        if not args.transmit or arm_from_args(args) != "both":
            parser.error("--paired-dispatch requires --transmit --arm both")
        if args.dual_send_gap_ms is None:
            args.dual_send_gap_ms = 50.
        if args.dual_send_gap_ms > 50.:
            parser.error("paired dispatch candidate uses at most 50 ms")
    if args.dual_send_gap_ms is not None and not args.transmit:
        parser.error("--dual-send-gap-ms requires --transmit and --arm both")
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
        if workspace == "expanded" and (args.profile != "taeuk" or args.benchmark):
            raise ValueError("expanded workspace requires Taeuk and live geometry checks")
        settings = upstream_settings() if args.profile == "taeuk" else None
        profile = reference_profile(settings, args) if settings is not None else profile_from_args(args)
        if args.dual_send_gap_ms is not None:
            configured_send_gap(settings, arm, args.dual_send_gap_ms)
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
        dual_send_gap_ms=args.dual_send_gap_ms,
        record_timing=args.record_timing_ms,
        paired_dispatch=args.paired_dispatch,
    )


if __name__ == "__main__":
    main()
