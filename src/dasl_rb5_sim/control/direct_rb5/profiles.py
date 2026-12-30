'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import EXPANDED_JOINT_TRAVEL_MAX, EXPANDED_LOWER_MM, EXPANDED_UPPER_MM, JOINT_TRAVEL_DEG, LEAD_MM, PERIOD, SIDES, TRAVEL_MM, configured_send_gap, recording_timing, vector
from .configuration import real_config, repo_root
from types import SimpleNamespace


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
    root = repo_root() if root is None else Path(root)
    config = real_config()['upstream']
    real, robot = root / config['real'], root / config['robot']
    for path in (real, robot):
        if not path.is_file():
            raise FileNotFoundError(f"Upstream configuration missing: {path}")
    settings, _ = load_settings(real, real=True, robot_path=robot)
    if not np.isclose(settings.servo.period_s, PERIOD):
        raise ValueError("expected upstream 20 ms servo period")
    timing = real_config()['timing']
    if settings.safety.max_gap_s != timing['upstream_max_gap_s'] or settings.safety.max_late_cycles != timing['max_late_cycles']:
        raise ValueError('upstream timing differs from the published baseline')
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
        requested = "commissioning" if explicit_travel or getattr(args, "benchmark", False) else real_config()["workspace"]["default"]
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
        return lambda side, p: RectangularRange(p, rotations[side], real_config()['workspace']['rectangular_half_mm'])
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


def configured_profile(args, settings=None, config=None, environ=None):
    """Apply local named profile defaults without widening upstream limits."""
    config = real_config() if config is None else config
    local = config["profiles"][args.profile]
    if settings is None:
        # CLI > environment > local commissioning settings.
        environ = os.environ if environ is None else environ
        values = {}
        for field, env, _ in PROFILE_FIELDS:
            requested = getattr(args, field, None)
            values[field] = float(environ.get(env,local[field]) if requested is None else requested)
        p = OperatingProfile(**values)
        if any(getattr(p, field) > cap for field,cap in local.items()):
            raise ValueError("commissioning request exceeds local profile")
        return p

    # Validate the complete local profile through the original upstream gate.
    local_profile = reference_profile(settings, SimpleNamespace(**local))
    values = dict(vars(args))
    for field in ("speed_mm_s","tangential_speed_mm_s","accel_mm_s2"):
        cap = getattr(local_profile,field)
        if values.get(field) is None:
            values[field] = cap
        elif values[field] > cap + 1e-9:
            raise ValueError(f"{field} exceeds local Taeuk profile")
    caps = np.asarray(local_profile.joint_caps_deg_s)
    uniform = values.get("joint_speed_deg_s")
    joints = values.get("joint_caps_deg_s")
    if uniform is not None and joints is not None:
        raise ValueError("choose --joint-speed or --joint-speeds, not both")
    if uniform is not None:
        if not np.isfinite(uniform) or not 0 < uniform <= max(caps) + 1e-9:
            raise ValueError(f"uniform joint speed ceiling must be in (0, {max(caps):g}]")
        values["joint_caps_deg_s"] = np.minimum(caps, uniform).tolist()
        values["joint_speed_deg_s"] = None
    elif joints is None:
        values["joint_caps_deg_s"] = caps.tolist()
    elif len(joints) != 6 or np.any(np.asarray(joints) > caps + 1e-9):
        raise ValueError("joint caps exceed local Taeuk profile")
    if values.get("lead_mm") is None:
        values["lead_mm"] = min(local_profile.lead_mm,
            settings.mapping.lead_per_step * max(values["speed_mm_s"],values["tangential_speed_mm_s"]) * PERIOD)
    elif values["lead_mm"] > local_profile.lead_mm + 1e-9:
        raise ValueError("target lead exceeds local Taeuk profile")
    return reference_profile(settings,SimpleNamespace(**values))
