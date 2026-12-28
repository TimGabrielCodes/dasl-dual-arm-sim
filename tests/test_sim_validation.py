"""Simulation validation of the teleoperation decision path (requirements 2-10).

Runs the DASL dual-arm MuJoCo workstation through DualSimTeleop. Only the
actuator is replaced (SimActuator). See src/dasl_rb5_sim/validation/dual_sim.py.
"""

import mujoco as mj
import numpy as np
import pytest

from dasl_rb5_sim.inputs.virtual_leader import wrist_model
from dasl_rb5_sim.validation.dual_sim import LEADER_TO_WORLD, DualSimTeleop, SimConfig

SIDES = ("left", "right")
RELEASED = {"left": 0, "right": 0}
PRESSED = 256
ATOL_DEG = 1e-9


def harness(cfg=SimConfig(), arm=True):
    h = DualSimTeleop(cfg)
    if arm:
        ok, msg = h.arm_interlock()
        assert ok, msg
    return h


def leader(h):
    return {s: h.leader_home(s) for s in SIDES}


def settle(h, n=3):
    for _ in range(n):
        h.step(leader(h), RELEASED)


def set_joints(h, side, deg_by_index):
    addr = h.bridge.qpos_addresses[side]
    for i, v in deg_by_index.items():
        h.sim.data.qpos[addr[i]] = np.deg2rad(v)
    mj.mj_forward(h.sim.model, h.sim.data)


def moved(h, side):
    """Largest joint change from the start pose [deg]."""
    return np.abs(h.measured_state()[side] - h.home_deg[side]).max()


def drive(h, side, n, amp_deg=6.0, joint=3, sign=1.0, other_pressed=False):
    """Press `side` and sweep one leader joint. Returns the records of these cycles."""
    start = len(h.records)
    for k in range(n):
        a = leader(h)
        a[side][joint] += sign * np.deg2rad(amp_deg) * np.sin(np.pi * min(k, n - 1) / (n - 1))
        raw = {s: 0 for s in SIDES}
        raw[side] = PRESSED
        if other_pressed:
            raw["right" if side == "left" else "left"] = PRESSED
        h.step(a, raw)
    return h.records[start:]


# ---------- R2: independent left and right control --------------------------------------

def test_left_leader_moves_only_left_follower():
    h = harness()
    settle(h)
    drive(h, "left", 40)
    assert moved(h, "left") > 0.01
    assert moved(h, "right") <= ATOL_DEG


def test_right_leader_moves_only_right_follower():
    h = harness()
    settle(h)
    drive(h, "right", 40, sign=-1.0)
    assert moved(h, "right") > 0.01
    assert moved(h, "left") <= ATOL_DEG


# ---------- R3: simultaneous bimanual operation -----------------------------------------

def test_sequential_policy_rejects_both_clutches_pressed():
    h = harness(SimConfig(policy="sequential"))
    settle(h)
    drive(h, "left", 20, other_pressed=True)
    assert any("One active arm" in r for rec in h.records for r in rec.reasons)
    assert moved(h, "left") <= ATOL_DEG and moved(h, "right") <= ATOL_DEG


def test_simultaneous_policy_moves_both_arms_independently():
    h = harness(SimConfig(policy="simultaneous"))
    settle(h)
    for k in range(40):
        a = leader(h)
        a["left"][3] += np.deg2rad(6.0) * np.sin(np.pi * k / 39)
        a["right"][3] -= np.deg2rad(6.0) * np.sin(np.pi * k / 39)
        h.step(a, {"left": PRESSED, "right": PRESSED})
    accepted = {s: sum(1 for r in h.records if r.selected == s and r.accepted) for s in SIDES}
    assert accepted["left"] >= 10 and accepted["right"] >= 10
    assert moved(h, "left") > 0.01 and moved(h, "right") > 0.01


# ---------- R4: mapping and follower motion directions ----------------------------------

@pytest.mark.parametrize("side,sign", [("left", 1.0), ("right", -1.0)])
def test_motion_direction_matches_leader_frame_and_mounting(side, sign):
    h = harness()
    settle(h)
    wm = wrist_model(side)
    w0 = wm.wrist_center_mm(h.leader_home(side))
    records = drive(h, side, 25, amp_deg=6.0, sign=sign)
    accepted = [r for r in records if r.accepted]
    assert accepted, "no accepted motion to check"
    achieved_disp = accepted[-1].achieved - h.home_tcp[side]

    a_last = leader(h)[side].copy()
    a_last[3] += sign * np.deg2rad(6.0) * np.sin(np.pi * 20 / 24)
    dw = wm.wrist_center_mm(a_last) - w0
    expected = h.rig.rotation(side).T @ (LEADER_TO_WORLD @ dw)

    cos = float(achieved_disp @ expected / np.linalg.norm(achieved_disp) / np.linalg.norm(expected))
    assert cos > 0.99, (cos, achieved_disp, expected)


# ---------- R5: clutch engagement, release and re-engagement ----------------------------

def test_engage_release_reengage_without_jump():
    h = harness()
    settle(h)
    drive(h, "left", 30)
    pre_release = h.records[-1].achieved if h.records[-1].accepted else None
    for _ in range(10):
        h.step(leader(h), RELEASED)
    release_records = h.records[-10:]
    assert not any(r.accepted for r in release_records)

    records = drive(h, "left", 30)
    first = next(r for r in records if r.accepted)
    limit = h.limits.max_step_mm + 1e-6
    assert np.linalg.norm(first.requested - first.measured_tcp) <= limit

    accepted = [r for r in h.records if r.accepted]
    steps = [np.linalg.norm(b.requested - a.requested) for a, b in zip(accepted, accepted[1:])]
    assert max(steps) <= limit
    assert pre_release is not None


# ---------- R6: joint limits, singularity margins, workspace, recovery -------------------

def test_joint_limit_margin_blocks_command_without_motion():
    h = harness()
    settle(h)
    set_joints(h, "left", {2: 158.0})  # J3 within 10 deg of its 165 deg limit
    before = h.measured_state()["left"].copy()
    rec = drive(h, "left", 5, joint=2)[-1]
    assert not rec.accepted and any("from its limit" in r for r in rec.reasons)
    np.testing.assert_allclose(h.measured_state()["left"], before, atol=ATOL_DEG)


def test_singularity_margin_blocks_command_without_motion():
    h = harness()
    settle(h)
    set_joints(h, "left", {4: 2.0})  # J5 2 deg from the wrist singularity
    before = h.measured_state()["left"].copy()
    rec = drive(h, "left", 5, joint=3)[-1]
    assert not rec.accepted and any("J5" in r for r in rec.reasons)
    np.testing.assert_allclose(h.measured_state()["left"], before, atol=ATOL_DEG)


def test_no_recovery_exception_in_physical_policy():
    """Documents current policy: inside a stop region no command is accepted, even a moving-out one."""
    h = harness()
    settle(h)
    set_joints(h, "left", {4: 5.0})
    rec = drive(h, "left", 5, joint=3, sign=1.0)[-1]
    assert not rec.accepted


def test_workspace_envelope_bounds_achieved_motion():
    h = harness(SimConfig(travel_mm=8.0))
    settle(h)
    drive(h, "left", 80, amp_deg=20.0)
    accepted = [r for r in h.records if r.accepted]
    assert accepted
    deviation = max(np.linalg.norm(r.achieved - h.home_tcp["left"]) for r in accepted)
    assert deviation <= 8.0 + 1.0, deviation


# ---------- R7: workstation, self-collision and inter-arm clearance ---------------------

def test_workstation_clearance_blocks_low_pose():
    h = harness()
    settle(h)
    set_joints(h, "left", {1: h.home_deg["left"][1] + 60.0})
    before = h.measured_state()["left"].copy()
    rec = drive(h, "left", 5, joint=3)[-1]
    assert not rec.accepted and any("clearance" in r.lower() for r in rec.reasons)
    np.testing.assert_allclose(h.measured_state()["left"], before, atol=ATOL_DEG)


SELF_CONTACT_Q = [38.4, 82.6, 14.4, 156.6, 113.7, -179.0]  # found by sampling; RB5 self-contact


def test_self_collision_blocks_command():
    h = harness()
    settle(h)
    set_joints(h, "left", dict(enumerate(SELF_CONTACT_Q)))
    reason = h.envelope.state_clearance(h.measured_state())
    assert reason and "RB5 self-contact" in reason
    rec = drive(h, "left", 3, joint=3)[-1]
    assert not rec.accepted


INTER_ARM_RIGHT_Q = [-115.4, 159.8, 5.5, -130.6, 38.4, 94.1]  # found by sampling; ~41.8 mm


def test_inter_arm_clearance_blocks_both_arms():
    h = harness()
    settle(h)
    set_joints(h, "right", dict(enumerate(INTER_ARM_RIGHT_Q)))
    reason = h.envelope.state_clearance(h.measured_state())
    assert reason and "Inter-arm" in reason
    rec = drive(h, "left", 3, joint=3)[-1]
    assert not rec.accepted and any("Inter-arm" in r for r in rec.reasons)


# ---------- R8: stale telemetry, invalid inputs, watchdog, interlock latching -----------

def test_stale_telemetry_is_rejected_and_latches_interlock():
    h = harness()
    settle(h)
    drive(h, "left", 10)
    a = leader(h)
    rec = h.step(a, {"left": PRESSED, "right": 0}, telemetry_age_s=0.5)
    assert not rec.accepted and any("stale telemetry" in r for r in rec.reasons)
    assert "STALE" in (h.interlock.fault or "")

    # Fresh telemetry is not enough: the latch holds while the clutch stays pressed.
    rec = h.step(a, {"left": PRESSED, "right": 0})
    assert not rec.accepted and any(r.startswith("interlock") for r in rec.reasons)

    for _ in range(3):
        h.step(leader(h), RELEASED)
    ok, msg = h.arm_interlock()
    assert ok, msg


@pytest.mark.parametrize("case", ["nan_angles", "short_vector", "handle_read_failed", "joint_out_of_range"])
def test_invalid_leader_inputs_are_rejected_without_motion(case):
    h = harness()
    settle(h)
    before = h.measured_state()
    a = leader(h)
    raw = {"left": PRESSED, "right": 0}
    if case == "nan_angles":
        a["left"] = np.full(7, np.nan)
    elif case == "short_vector":
        a["left"] = np.zeros(5)
    elif case == "handle_read_failed":
        raw["left"] = None
    elif case == "joint_out_of_range":
        a["left"][0] = 10.0
    rec = h.step(a, raw)
    assert not rec.accepted and rec.reasons
    assert np.array_equal(h.measured_state()["left"], before["left"]) or np.abs(h.measured_state()["left"] - before["left"]).max() <= ATOL_DEG


def test_watchdog_expiration_rejects_late_send_and_blocks_until_release():
    h = harness()
    settle(h)
    drive(h, "left", 5)
    h.t += 0.10  # the control loop stalls for 100 ms
    before = h.measured_state()["left"].copy()
    rec = h.step(leader(h), {"left": PRESSED, "right": 0})
    assert not rec.accepted and any(r.startswith("late") for r in rec.reasons)
    np.testing.assert_allclose(h.measured_state()["left"], before, atol=ATOL_DEG)

    # After a late rejection the stream stays blocked until the clutch is released.
    rec = h.step(leader(h), {"left": PRESSED, "right": 0})
    assert not rec.accepted and any(r.startswith("late") for r in rec.reasons)
    for _ in range(3):
        h.step(leader(h), RELEASED)
    ok, msg = h.arm_interlock()
    assert ok, msg
    drive(h, "left", 30)
    assert any(r.accepted for r in h.records[-30:])


def test_interlock_cannot_arm_while_a_clutch_is_pressed():
    h = DualSimTeleop(SimConfig())
    ok, msg = h.arm_interlock({"left": PRESSED, "right": 0})
    assert not ok and "RELEASE BOTH CLUTCHES" in msg


# ---------- R9: rejected commands cause no motion and no transmission -------------------

def _scenario(name):
    h = harness(arm=(name != "not_armed"))
    settle(h)
    drive(h, "left", 4)
    if name == "stale":
        return h, dict(telemetry_age_s=0.5)
    if name == "not_armed":
        return h, {}
    if name == "joint_margin":
        set_joints(h, "left", {2: 158.0})
        return h, {}
    if name == "workstation":
        set_joints(h, "left", {1: h.home_deg["left"][1] + 60.0})
        return h, {}
    if name == "invalid_leader":
        return h, {"bad_leader": True}
    raise AssertionError(name)


@pytest.mark.parametrize("name", ["stale", "not_armed", "joint_margin", "workstation", "invalid_leader"])
def test_rejected_commands_do_not_move_or_transmit(name):
    h, opts = _scenario(name)
    before = h.measured_state()
    commands_before = sum(len(a.commands) for a in h.actuators.values())
    transmitted_before = sum(s.transmitted_count for s in h.senders.values())

    a = leader(h)
    raw = {"left": PRESSED, "right": 0}
    if opts.get("bad_leader"):
        a["left"] = np.full(7, np.nan)
    rec = h.step(a, raw, telemetry_age_s=opts.get("telemetry_age_s", 0.0))

    assert not rec.accepted
    for s in SIDES:
        assert np.abs(h.measured_state()[s] - before[s]).max() <= ATOL_DEG
    assert sum(len(a.commands) for a in h.actuators.values()) == commands_before
    assert sum(s.transmitted_count for s in h.senders.values()) == transmitted_before


# ---------- R10: recorded requested/achieved poses, tracking and timing -----------------

def test_records_hold_requested_achieved_tracking_and_timing():
    h = harness()
    settle(h)
    drive(h, "left", 40)
    accepted = [r for r in h.records if r.accepted]
    assert len(accepted) >= 20
    for r in accepted:
        assert np.isfinite(r.requested).all() and np.isfinite(r.achieved).all()
        assert np.isfinite(r.tracking_error_mm) and r.tracking_error_mm >= 0.0
        assert np.isfinite(r.dq).all()
        assert np.isfinite(r.wall_ms)
    rejected = [r for r in h.records if not r.accepted and r.requested is not None]
    assert all(r.reasons for r in rejected)
    assert max(r.wall_ms for r in h.records) < 100.0


def test_actuator_tracking_error_is_measured_when_lagged():
    h = harness(SimConfig(tracking_alpha=0.8))
    settle(h)
    drive(h, "left", 40)
    errs = [r.tracking_error_mm for r in h.records if r.accepted]
    assert max(errs) > 0.0  # a lagged actuator must show a nonzero tracking error


def test_tracking_error_gate_rejects_a_lagging_actuator():
    """The gate's tracking check is live in simulation: a lagging actuator above tolerance is refused."""
    h = harness(SimConfig(tracking_alpha=0.5, tracking_tol_deg=0.05))
    settle(h)
    drive(h, "left", 40)
    rejects = [r for r in h.records if not r.accepted and any("tracking error" in x for x in r.reasons)]
    assert rejects, "expected tracking-error rejections"


def test_tracking_check_passes_with_a_tracking_actuator():
    h = harness(SimConfig(tracking_alpha=1.0))
    settle(h)
    drive(h, "left", 40)
    assert not any("tracking error" in x for r in h.records for x in r.reasons)
