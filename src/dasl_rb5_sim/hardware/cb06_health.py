"""Live health checks for CB06 state and RB-Y1 leader frames.

These checks mirror the field checks in examples/dual_cb06_leader_motion.py
read_pair(), but they REPORT problems instead of raising, so the shared
physical command gate can record the real values. Every missing or malformed
field fails closed: the arm is reported not ok with a reason.

Read-only. Nothing here sends a command.
"""

from dataclasses import dataclass
import math

import numpy as np

ACTIVE_STATES = (1, 3)
IDLE_STATES = (1,)
MAX_SPEED_RATIO = 0.100001
REAL_MODE = 0


@dataclass(frozen=True)
class CB06Health:
    """state_ok covers everything except tracking; tracking_error_deg is the
    max |measured - reference| in degrees, or NaN when it cannot be computed."""

    state_ok: bool
    real_mode: bool
    tracking_error_deg: float
    reasons: tuple = ()

    @property
    def ok(self):
        return self.state_ok and math.isfinite(self.tracking_error_deg)


def _field(obj, name):
    try:
        return getattr(obj, name)
    except AttributeError as exc:
        raise _Missing(name) from exc


# Packed-field decoding follows the manufacturer's packed-field notes (the
# reqdata data-structure page, "Data Structure (reqdata)", v6.10, written for
# software 4.3.1). Packed fields are masked to their documented bits; the
# other bits are not safety data. The masks are:
#   real_vs_simulation_mode  & 0b1111   (0 = real, 1 = simulation)
#   init_state_info          & 0b111111 (6 = activation done)
#   is_freedrive_mode        & 0b11
#   op_stat_collision_occur  & 0b11     (lower 2 bits valid)
#   op_stat_self_collision   bits 0-1 = self-collision (0 or 1);
#                            bits 2-3 = previous out-collision state;
#                            bits 4-31 = control box time zone (not decoded)
#   op_stat_sos_flag         & 0b111111 (0..12)
#   op_stat_ems_flag         & 0b111111 (0..4)
#   op_stat_soft_estop_occur 0 or 1 (no packing documented)
# Any decoded value outside its documented set is reported as invalid and
# fails closed.
MODE_MASK = 0b1111
INIT_MASK = 0b111111
FREEDRIVE_MASK = 0b11


def strict_int(value, name):
    """Return value as int only if it is a real integer; never truncate."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} is not an integer ({value!r})")
    return int(value)


def controller_state_reasons(sdata):
    """Reasons the controller is not in a safe, real, activated state.

    Raises _Missing for absent fields and ValueError for non-integers, so
    callers fail closed.
    """
    reasons = []
    mode = strict_int(_field(sdata, "real_vs_simulation_mode"), "real_vs_simulation_mode") & MODE_MASK
    if mode != REAL_MODE:
        reasons.append(f"controller mode is not real (mode {mode})")

    init = strict_int(_field(sdata, "init_state_info"), "init_state_info") & INIT_MASK
    if init != 6:
        reasons.append(f"initialization incomplete ({init})")

    freedrive = strict_int(_field(sdata, "is_freedrive_mode"), "is_freedrive_mode") & FREEDRIVE_MASK
    if freedrive != 0:
        reasons.append("freedrive active")

    if strict_int(_field(sdata, "collision_detect_onoff"), "collision_detect_onoff") != 1:
        reasons.append("collision detection is off")

    reasons.extend(controller_fault_reasons(sdata))
    return reasons


def controller_fault_reasons(sdata):
    """Reasons the controller reports a fault, using the documented decoding."""
    reasons = []

    collision = strict_int(_field(sdata, "op_stat_collision_occur"), "op_stat_collision_occur") & 0b11
    if collision:
        reasons.append(f"out-collision reported (op_stat_collision_occur bits={collision})")

    self_word = strict_int(_field(sdata, "op_stat_self_collision"), "op_stat_self_collision")
    self_now = self_word & 0b11
    previous = (self_word >> 2) & 0b11
    if self_now not in (0, 1):
        reasons.append(f"self-collision field invalid (bits 0-1 = {self_now})")
    elif self_now == 1:
        reasons.append("self-collision reported")
    if previous:
        reasons.append(f"previous out-collision state {previous}")

    sos = strict_int(_field(sdata, "op_stat_sos_flag"), "op_stat_sos_flag") & 0b111111
    if sos not in range(13):
        reasons.append(f"device error field invalid (op_stat_sos_flag={sos})")
    elif sos:
        reasons.append(f"device error reported (op_stat_sos_flag={sos})")

    ems = strict_int(_field(sdata, "op_stat_ems_flag"), "op_stat_ems_flag") & 0b111111
    if ems not in range(5):
        reasons.append(f"kinematics e-stop field invalid (op_stat_ems_flag={ems})")
    elif ems:
        reasons.append(f"kinematics e-stop reported (op_stat_ems_flag={ems})")

    pause = strict_int(_field(sdata, "op_stat_soft_estop_occur"), "op_stat_soft_estop_occur")
    if pause not in (0, 1):
        reasons.append(f"pause field invalid (op_stat_soft_estop_occur={pause})")
    elif pause:
        reasons.append("pause reported (op_stat_soft_estop_occur=1)")
    return reasons


class _Missing(Exception):
    def __init__(self, name):
        super().__init__(name)
        self.name = name


def assess_cb06(sdata, *, active):
    """Assess one CB06 state packet's sdata. Never raises on bad data."""
    reasons = []
    real_mode = False
    try:
        reasons.extend(controller_state_reasons(sdata))
        real_mode = (
            strict_int(_field(sdata, "real_vs_simulation_mode"), "real_vs_simulation_mode")
            & MODE_MASK
        ) == REAL_MODE

        speed = float(_field(sdata, "default_speed"))
        if not 0 < speed <= MAX_SPEED_RATIO:
            reasons.append(f"speed bar out of range ({speed})")

        state = int(_field(sdata, "robot_state"))
        allowed = ACTIVE_STATES if active else IDLE_STATES
        if state not in allowed:
            reasons.append(f"robot state {state} not in {allowed}")

        measured = np.asarray(_field(sdata, "jnt_ang"), dtype=float).reshape(-1)
        reference = np.asarray(_field(sdata, "jnt_ref"), dtype=float).reshape(-1)
        if measured.shape != (6,) or reference.shape != (6,):
            reasons.append("joint vectors are not six values")
            tracking = math.nan
        elif not (np.isfinite(measured).all() and np.isfinite(reference).all()):
            reasons.append("non-finite joint feedback")
            tracking = math.nan
        else:
            tracking = float(np.max(np.abs(measured - reference)))
    except _Missing as exc:
        reasons.append(f"missing CB06 field {exc.name}")
        tracking = math.nan
    except (TypeError, ValueError) as exc:
        reasons.append(f"invalid CB06 field value ({exc})")
        tracking = math.nan

    state_ok = not reasons
    return CB06Health(
        state_ok=state_ok,
        real_mode=real_mode,
        tracking_error_deg=tracking,
        reasons=tuple(reasons),
    )


def assess_leader_frame(frame):
    """Return (ok, reason) for one RB-Y1 frame. Stale frames are rejected
    earlier by HardwareLeaderSource.latest(), which raises."""
    try:
        q = np.asarray(frame.q, dtype=float)
        raw_left = int(frame.raw_left)
        raw_right = int(frame.raw_right)
    except (AttributeError, TypeError, ValueError) as exc:
        return False, f"invalid leader frame ({exc})"
    if not np.isfinite(q).all():
        return False, "non-finite leader joints"
    for name, raw in (("left", raw_left), ("right", raw_right)):
        if ((raw >> 8) & 255) not in (0, 1):
            return False, f"invalid {name} clutch byte"
    return True, None
