'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
import os
import numpy as np


from .configuration import real_config

CONFIG = real_config()

SIDES = ("left", "right")


PERIOD = CONFIG['timing']['period_s']


MAX_AGE = CONFIG['timing']['max_telemetry_age_s']


TRACKING_ACTIVE_DEG = 0.5


TRACKING_IDLE_DEG = 0.1


class MotionInterrupted(RuntimeError):
    """A proposal was discarded; stop and require a deliberate clutch reset."""


class StaleLeaderFrame(RuntimeError):
    """No fresh leader data; no motion may be submitted for this cycle."""


TRAVEL_MM = CONFIG['workspace']['commissioning_radius_mm']


JOINT_TRAVEL_DEG = CONFIG['workspace']['joint_travel_max_deg']


EXPANDED_JOINT_TRAVEL_MAX = CONFIG['workspace']['expanded_joint_travel_max_deg']


EXPANDED_LOWER_MM = tuple(CONFIG['workspace']['expanded_lower_mm'])


EXPANDED_UPPER_MM = tuple(CONFIG['workspace']['expanded_upper_mm'])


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
    if not np.isfinite(requested) or not base <= requested <= CONFIG['timing']['dual_send_gap_max_ms']/1000.:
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


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise RuntimeError(f"invalid {size}-component vector")
    return a.copy()
