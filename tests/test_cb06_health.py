"""Live CB06 and leader health checks for the physical command gate.

Offline only: fake packets, no hardware. Each failure condition has a test,
and a cross-check confirms the new assessment rejects exactly what the legacy
read_pair() rejects.
"""
import importlib
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.hardware.cb06_health import (  # noqa: E402
    assess_cb06,
    assess_leader_frame,
)
from dasl_rb5_sim.safety.command_gate import CommandGate, GateInputs  # noqa: E402

legacy = importlib.import_module("dasl_rb5_sim.hardware.cb06_pair")

POSE = np.array([70.14, -1.38, 117.63, 63.76, -109.88, 0.0])


def sdata(**over):
    base = dict(
        real_vs_simulation_mode=0,
        init_state_info=6,
        is_freedrive_mode=0,
        collision_detect_onoff=1,
        op_stat_collision_occur=0,
        op_stat_self_collision=0,
        op_stat_sos_flag=0,
        op_stat_ems_flag=0,
        op_stat_soft_estop_occur=0,
        default_speed=0.05,
        robot_state=1,
        jnt_ang=POSE.tolist(),
        jnt_ref=POSE.tolist(),
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def without(name):
    d = sdata()
    delattr(d, name)
    return d


# ---- assessment: good state ------------------------------------------------

def test_healthy_idle_arm_is_ok():
    h = assess_cb06(sdata(), active=False)
    assert h.state_ok and h.real_mode and h.ok
    assert h.reasons == ()
    assert h.tracking_error_deg == 0.0


def test_healthy_active_arm_accepts_moving_states():
    for state in (1, 3):
        assert assess_cb06(sdata(robot_state=state), active=True).state_ok


def test_stationary_identical_readings_are_not_treated_as_stale():
    h = assess_cb06(sdata(), active=True)
    assert h.state_ok and h.tracking_error_deg == 0.0


def test_tracking_value_is_reported_not_thresholded():
    ref = POSE.copy()
    ref[2] += 0.7
    h = assess_cb06(sdata(jnt_ref=ref.tolist()), active=True)
    assert h.state_ok  # tolerance is the gate's decision
    assert h.tracking_error_deg == pytest.approx(0.7)


# ---- assessment: each failure condition ------------------------------------

@pytest.mark.parametrize("over, expect", [
    ({"real_vs_simulation_mode": 1}, "not real"),
    ({"init_state_info": 3}, "initialization"),
    ({"is_freedrive_mode": 1}, "freedrive"),
    ({"collision_detect_onoff": 0}, "collision detection"),
    ({"op_stat_collision_occur": 1}, "reported"),
    ({"op_stat_self_collision": 2}, "invalid"),
    ({"op_stat_ems_flag": 1}, "reported"),
    ({"op_stat_soft_estop_occur": 1}, "reported"),
    ({"default_speed": 0.2}, "speed bar"),
    ({"default_speed": 0.0}, "speed bar"),
    ({"robot_state": 2}, "robot state"),
])
def test_each_controller_failure_is_reported_and_fails_closed(over, expect):
    h = assess_cb06(sdata(**over), active=True)
    assert not h.state_ok
    assert not h.ok
    assert any(expect in r for r in h.reasons), h.reasons


def test_simulation_mode_is_not_accepted_for_physical_commands():
    h = assess_cb06(sdata(real_vs_simulation_mode=1), active=True)
    assert not h.real_mode and not h.state_ok


def test_idle_arm_moving_state_is_rejected():
    assert not assess_cb06(sdata(robot_state=3), active=False).state_ok


@pytest.mark.parametrize("field", [
    "real_vs_simulation_mode", "init_state_info", "is_freedrive_mode",
    "collision_detect_onoff", "op_stat_collision_occur", "default_speed",
    "robot_state", "jnt_ang", "jnt_ref",
])
def test_missing_field_fails_closed(field):
    h = assess_cb06(without(field), active=True)
    assert not h.state_ok and not h.ok
    assert any(f"missing CB06 field {field}" in r for r in h.reasons)


def test_nan_measured_joint_fails_closed():
    bad = POSE.copy()
    bad[1] = math.nan
    h = assess_cb06(sdata(jnt_ang=bad.tolist()), active=True)
    assert not h.state_ok and not h.ok
    assert math.isnan(h.tracking_error_deg)


def test_nan_reference_joint_fails_closed():
    bad = POSE.copy()
    bad[5] = math.inf
    h = assess_cb06(sdata(jnt_ref=bad.tolist()), active=True)
    assert not h.ok


def test_wrong_joint_count_fails_closed():
    h = assess_cb06(sdata(jnt_ang=POSE[:5].tolist()), active=True)
    assert not h.ok
    assert any("six" in r for r in h.reasons)


def test_non_numeric_joint_fails_closed():
    h = assess_cb06(sdata(jnt_ang=["abc"] * 6), active=True)
    assert not h.ok


# ---- cross-check against the legacy strict reader --------------------------

class _Channel:
    def __init__(self, d):
        self.d = d

    def request_data(self, timeout):
        return types.SimpleNamespace(sdata=self.d)


CROSS_CASES = [
    dict(),
    dict(robot_state=3),
    dict(real_vs_simulation_mode=1),
    dict(init_state_info=3),
    dict(op_stat_collision_occur=1),
    dict(default_speed=0.2),
    dict(collision_detect_onoff=0),
    dict(robot_state=2),
]


@pytest.mark.parametrize("over", CROSS_CASES)
def test_new_assessment_agrees_with_legacy_reader(over):
    """The legacy reader raises for a side iff the new check reports it bad."""
    d = sdata(**over)
    chans = {"left": _Channel(d), "right": _Channel(d)}
    try:
        legacy.read_pair(chans, active="left")
        legacy_ok = True
    except RuntimeError:
        legacy_ok = False
    new_ok = (
        assess_cb06(d, active=True).state_ok
        and assess_cb06(d, active=False).state_ok
    )
    assert legacy_ok == new_ok


# ---- leader frame ----------------------------------------------------------

def _frame(**over):
    base = dict(q=np.zeros((2, 7)), raw_left=0, raw_right=0)
    base.update(over)
    return types.SimpleNamespace(**base)


def test_valid_leader_frame_is_ok():
    assert assess_leader_frame(_frame()) == (True, None)


def test_non_finite_leader_joint_is_rejected():
    q = np.zeros((2, 7))
    q[0, 3] = math.nan
    ok, reason = assess_leader_frame(_frame(q=q))
    assert not ok and "non-finite" in reason


@pytest.mark.parametrize("raw", [2 << 8, 255 << 8])
def test_invalid_clutch_byte_is_rejected(raw):
    ok, reason = assess_leader_frame(_frame(raw_left=raw))
    assert not ok and "clutch" in reason


def test_leader_frame_missing_field_is_rejected():
    ok, _ = assess_leader_frame(types.SimpleNamespace(q=np.zeros((2, 7))))
    assert not ok


# ---- the gate uses the real values ----------------------------------------

def _gate_inputs(**over):
    base = dict(
        side="left",
        target_mm=np.array([100.0, 0.0, 300.0]),
        dq_deg=np.zeros(6),
        max_dq_deg=np.full(6, 1.0),
        telemetry_age_s=0.01,
        max_age_s=0.1,
        tracking_error_deg=0.1,
        tracking_tol_deg=0.5,
        interlock_allowed=True,
        late_gap_s=0.02,
        max_gap_s=0.03,
    )
    base.update(over)
    return GateInputs(**base)


def test_gate_accepts_small_real_tracking_error():
    assert CommandGate().evaluate(_gate_inputs()).accepted


def test_gate_rejects_real_tracking_error_over_tolerance():
    d = CommandGate().evaluate(_gate_inputs(tracking_error_deg=0.9))
    assert not d.accepted
    assert any("tracking error" in r for r in d.reasons)


def test_gate_rejects_nan_tracking_error():
    d = CommandGate().evaluate(_gate_inputs(tracking_error_deg=math.nan))
    assert not d.accepted


def test_gate_rejects_reported_controller_fault():
    d = CommandGate().evaluate(
        _gate_inputs(controller_faults=("controller mode is not real (mode 1)",))
    )
    assert not d.accepted
    assert any("controller" in r for r in d.reasons)


# ---- packed-field decoding (regression) -----------------------------------
# Decoding follows the manufacturer's packed-field notes (reqdata v6.10):
#   op_stat_self_collision bits 0-1 = self-collision, bits 2-3 = previous
#   out-collision state, bits 4-31 = control box time zone (not safety data).
# Realistic controller word observed on hardware: 2094772640 = 0x7CDBB1A0.
# Its bits 0-3 are 0, so the decoded state is clear.

REALISTIC_SELF_WORD = 2094772640  # 0x7CDBB1A0: bits 0-3 clear, time-zone bits set


def test_realistic_packed_self_collision_word_is_clear():
    assert REALISTIC_SELF_WORD & 0b11 == 0
    h = assess_cb06(sdata(op_stat_self_collision=REALISTIC_SELF_WORD), active=True)
    assert h.state_ok, h.reasons


@pytest.mark.parametrize("word, expect", [
    (REALISTIC_SELF_WORD | 0b01, "self-collision reported"),
    (REALISTIC_SELF_WORD | 0b10, "invalid"),
    (REALISTIC_SELF_WORD | 0b100, "previous out-collision"),
    (REALISTIC_SELF_WORD | 0b1000, "previous out-collision"),
])
def test_self_collision_packed_bits_are_decoded(word, expect):
    h = assess_cb06(sdata(op_stat_self_collision=word), active=True)
    assert not h.state_ok
    assert any(expect in r for r in h.reasons), h.reasons


@pytest.mark.parametrize("over, expect", [
    ({"op_stat_collision_occur": 2}, "out-collision"),
    ({"op_stat_sos_flag": 13}, "device error field invalid"),
    ({"op_stat_sos_flag": 3}, "device error reported"),
    ({"op_stat_ems_flag": 5}, "kinematics e-stop field invalid"),
    ({"op_stat_soft_estop_occur": 3}, "pause field invalid"),
    ({"real_vs_simulation_mode": 1}, "not real"),
    ({"real_vs_simulation_mode": 0x11}, "not real"),
    ({"init_state_info": 5}, "initialization"),
    ({"is_freedrive_mode": 1}, "freedrive"),
    ({"real_vs_simulation_mode": 0.5}, "invalid CB06 field"),
])
def test_out_of_range_or_faulty_values_fail_closed(over, expect):
    h = assess_cb06(sdata(**over), active=True)
    assert not h.state_ok
    assert any(expect in r for r in h.reasons), h.reasons


def test_documented_masks_ignore_non_safety_bits():
    # Mode masks to 0b1111, init to 0b111111, freedrive to 0b11.
    h = assess_cb06(sdata(real_vs_simulation_mode=0x10, init_state_info=6 | 0x40,
                          is_freedrive_mode=4), active=True)
    assert h.state_ok, h.reasons


def test_legacy_readers_use_the_same_decoding():
    from dasl_rb5_sim.hardware.cb06_health import controller_fault_reasons
    assert controller_fault_reasons(sdata(op_stat_self_collision=REALISTIC_SELF_WORD)) == []
    assert controller_fault_reasons(sdata(op_stat_self_collision=REALISTIC_SELF_WORD | 1))
