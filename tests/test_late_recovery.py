"""Late-cycle recovery and timing policy: policy unit tests, then the production loop against mocks.

Recovery is disabled by default and the default timing policy is our 20 ms budget. Integration tests
set both explicitly, so the default behaviour is checked as well.

Late cycles are produced by overrunning the end-of-cycle sleep: the next cycle starts late with no
in-cycle work. Recorded signatures (preflight plus gap) add a planning stall to the cycle after the
overrun, so the in-cycle work itself is also long.
"""

import re
import sys
import time

import numpy as np
import pytest

import physical_loop_harness as H
from dasl_rb5_sim.control.dual_cycle import CycleKinematics
from dasl_rb5_sim.control.late_recovery import (
    DEFAULT_LATE_RECOVERY,
    DEFAULT_TIMING_POLICY,
    HOLD,
    STOP,
    TIMING_OUR_BUDGET,
    TIMING_TAEUK,
    LateCycleCounter,
    LateRecoveryConfig,
    check_timing_policy,
)

phys = H.phys
ENABLED = LateRecoveryConfig(enabled=True, max_consecutive_late=3)
OVERRUN_S = 0.045  # default end-of-cycle overrun; tests may replace the module value
NATURAL_GAP_S = 0.0202  # nominal send gap with no overrun (measured-pose benchmark median, 20.20 ms)

# Recorded failures supplied by the operator. The transmission gap is measured at send time, so it
# is the tail since the previous send plus this cycle's preflight. The tail is therefore
# gap - preflight: about 12.2 ms (right) and 10.1 ms (left), not a full period.
RECORDED = {
    "right": dict(preflight_s=0.02201, gap_s=0.03418),
    "left": dict(preflight_s=0.02118, gap_s=0.03126),
}
GAP_RE = re.compile(r"before transmission: gap=([0-9.]+) ms")


# ---- policy ---------------------------------------------------------------------------------
def test_default_recovery_is_disabled_and_matches_taeuk_limit():
    assert DEFAULT_LATE_RECOVERY.enabled is False
    assert DEFAULT_LATE_RECOVERY.max_consecutive_late == 3


def test_default_timing_policy_is_our_budget():
    assert DEFAULT_TIMING_POLICY == TIMING_OUR_BUDGET
    assert check_timing_policy(TIMING_TAEUK) == TIMING_TAEUK
    with pytest.raises(ValueError):
        check_timing_policy("hardware")


def test_disabled_policy_always_stops():
    c = LateCycleCounter(LateRecoveryConfig(enabled=False))
    assert [c.on_late() for _ in range(5)] == [STOP] * 5


def test_enabled_holds_until_the_third_consecutive_late_cycle():
    c = LateCycleCounter(ENABLED)
    assert c.on_late() == HOLD
    assert c.on_late() == HOLD
    assert c.on_late() == STOP
    assert c.consecutive == 3


def test_an_on_time_send_resets_the_run():
    c = LateCycleCounter(ENABLED)
    assert c.on_late() == HOLD
    assert c.on_late() == HOLD
    c.on_transmitted_on_time()
    assert c.consecutive == 0
    assert c.on_late() == HOLD
    assert c.on_late() == HOLD
    assert c.on_late() == STOP


def test_hold_count_is_recorded():
    c = LateCycleCounter(ENABLED)
    c.on_hold_sent()
    c.on_hold_sent()
    assert c.holds_sent == 2


@pytest.mark.parametrize("kwargs", [dict(enabled=1), dict(max_consecutive_late=0),
                                    dict(max_consecutive_late=2.5), dict(max_consecutive_late=True)])
def test_invalid_configuration_is_refused(kwargs):
    with pytest.raises(ValueError):
        LateRecoveryConfig(**kwargs)


# ---- production loop, mocked -----------------------------------------------------------------
def _raw(arm, value):
    return {"raw_left": value} if arm == "left" else {"raw_right": value}


class ControlledScript(H.Script):
    """Leader script whose clutch of `arm` can be released from a test callback."""

    def __init__(self, state, arm):
        super().__init__()
        self.state = state
        self.arm = arm

    def frame_for(self, i):
        frame = super().frame_for(i)
        if self.state.get("released"):
            setattr(frame, "raw_" + self.arm, 0)
        return frame


def _script(state=None, n=90, arm="right"):
    state = {} if state is None else state
    s = ControlledScript(state, arm)
    s.add(count=3, **_raw(arm, 0))
    s.add(count=n, motion=H.ramp_for(arm, 0.002, joint=0), **_raw(arm, 256))
    s.add(count=1, action="interrupt")
    return s, state


class OverrunClock:
    """Stands in for the time module inside the production module. Only sleep() changes.

    After the chosen number of approved sends, the sleep that closes that cycle overruns by
    OVERRUN_S (read from the module at call time), so the next cycle starts late.
    `on_overrun` runs at that point, so a test can put a condition into exactly that late cycle.
    """

    def __init__(self, ctx, approvals, on_overrun=None):
        self.ctx = ctx
        self.pending = sorted(approvals)
        self.on_overrun = on_overrun
        self.overruns = 0

    def __getattr__(self, name):
        return getattr(time, name)

    def approved_count(self):
        return sum(1 for k, _ in self.ctx.events if k == "approved")

    def sleep(self, seconds):
        if self.pending and self.approved_count() >= self.pending[0]:
            self.pending.pop(0)
            self.overruns += 1
            if self.on_overrun is not None:
                self.on_overrun(self.ctx)
            time.sleep(max(0.0, seconds + sys.modules[__name__].OVERRUN_S))
        else:
            time.sleep(seconds)


def _run(monkeypatch, approvals, *, config=ENABLED, on_overrun=None, state=None, script=None,
         ctx=None, arm="right", timing_policy=None):
    monkeypatch.setattr(phys, "LATE_RECOVERY", config)
    if script is None:
        script, state = _script(state, arm=arm)
    ctx = ctx or H.Context()
    clock = OverrunClock(ctx, approvals, on_overrun)
    monkeypatch.setattr(phys, "time", clock)
    out = H.run_physical(script, ctx=ctx, monkeypatch=monkeypatch, arm=arm,
                         timing_policy=timing_policy)
    return out, clock


def _index_of(out, kind, nth=0):
    return [i for i, (k, _) in enumerate(out.ctx.events) if k == kind][nth]


def test_disabled_by_default_a_single_overrun_still_stops_the_run(monkeypatch):
    assert phys.LATE_RECOVERY.enabled is False  # the module default, not a test override
    ctx = H.Context()
    script, _ = _script()
    clock = OverrunClock(ctx, [5])
    monkeypatch.setattr(phys, "time", clock)
    out = H.run_physical(script, ctx=ctx, monkeypatch=monkeypatch)
    assert clock.overruns == 1
    assert isinstance(out.error, RuntimeError)
    assert "deadline" in str(out.error)
    assert not out.of("late_hold")


def test_single_late_cycle_is_held_and_the_stream_continues(monkeypatch):
    out, clock = _run(monkeypatch, [5])
    assert clock.overruns == 1
    assert out.error is None
    holds = out.of("late_hold")
    assert len(holds) == 1
    idx = _index_of(out, "late_hold")
    later = [f for k, f in out.ctx.events[idx + 1:] if k == "approved"]
    assert len(later) > 10


def test_three_consecutive_late_cycles_stop_the_run(monkeypatch):
    out, clock = _run(monkeypatch, [5, 6, 7, 8])
    assert isinstance(out.error, RuntimeError)
    assert "consecutive late cycles" in str(out.error)
    assert len(out.of("late_hold")) == 2  # the third consecutive late cycle is the stop, not a hold


def test_isolated_late_cycles_do_not_accumulate(monkeypatch):
    out, clock = _run(monkeypatch, [5, 40])
    assert clock.overruns == 2
    # Host jitter can add further single late cycles; the requirement is only that no run stops.
    assert out.error is None
    assert len(out.of("late_hold")) >= 2


def test_clutch_release_in_the_late_cycle_blocks_the_hold(monkeypatch):
    state, marks = {}, {}

    def release(ctx):
        state["released"] = True
        marks["at"] = len(ctx.events)

    out, clock = _run(monkeypatch, [5], on_overrun=release, state=state)
    assert "at" in marks
    assert not out.of("late_hold")
    assert not [k for k, _ in out.ctx.events[marks["at"]:] if k == "approved"]


def test_telemetry_loss_in_the_late_cycle_blocks_the_hold(monkeypatch):
    marks = {}

    def lose_telemetry(ctx):
        ctx.follower_mode["right"] = "none"
        marks["at"] = len(ctx.events)

    out, clock = _run(monkeypatch, [5], on_overrun=lose_telemetry)
    assert "at" in marks
    assert not out.of("late_hold")
    assert not [k for k, _ in out.ctx.events[marks["at"]:] if k == "approved"]


def test_controller_fault_in_the_late_cycle_blocks_the_hold(monkeypatch):
    marks = {}

    def fault(ctx):
        ctx.device_error["right"] = 1  # controller reports a device error (op_stat_sos_flag)
        marks["at"] = len(ctx.events)

    out, clock = _run(monkeypatch, [5], on_overrun=fault)
    assert "at" in marks
    assert not out.of("late_hold")
    assert not [k for k, _ in out.ctx.events[marks["at"]:] if k == "approved"]


def test_planned_step_rejected_by_validation_is_not_held(monkeypatch):
    original = phys.DualEnvelope.candidate
    state = {"reject": False}

    def candidate(self, q_deg, side, dq_deg):
        info = original(self, q_deg, side, dq_deg)
        if state["reject"]:
            info = dict(info, clearance="test: collision during recovery")
        return info

    monkeypatch.setattr(phys.DualEnvelope, "candidate", candidate)
    out, clock = _run(monkeypatch, [5], on_overrun=lambda ctx: state.__setitem__("reject", True))
    assert not out.of("late_hold")
    rejects = out.of("rejected")
    assert rejects and any("collision" in " ".join(r["reasons"]) for r in rejects)


def test_frozen_target_is_revalidated_against_current_measured_pose(monkeypatch):
    """The held target gets its own fresh validation, and its increment is not zero."""
    ctx = H.Context()
    calls = []  # (events seen at the call, dq)
    original = phys.DualEnvelope.candidate

    def spy(self, q_deg, side, dq_deg):
        calls.append((len(ctx.events), np.asarray(dq_deg, float).copy()))
        return original(self, q_deg, side, dq_deg)

    monkeypatch.setattr(phys.DualEnvelope, "candidate", spy)
    marks = {}
    out, clock = _run(monkeypatch, [5], on_overrun=lambda c: marks.__setitem__("overrun", len(c.events)),
                      ctx=ctx)
    assert out.of("late_hold")
    hold = _index_of(out, "late_hold")
    late = [dq for n, dq in calls if marks["overrun"] <= n <= hold]
    assert late, "the held cycle must run the envelope check on its own increment"
    assert any(np.linalg.norm(dq) > 0.0 for dq in late), (
        "a zero increment against the previous command is not zero movement of the measured follower")


def test_held_target_failing_fresh_measured_validation_is_not_sent(monkeypatch):
    original = phys.DualEnvelope.candidate
    state = {"fail": False}

    def candidate(self, q_deg, side, dq_deg):
        info = original(self, q_deg, side, dq_deg)
        if state["fail"]:
            info = dict(info, clearance="test: fresh measured-pose clearance")
        return info

    monkeypatch.setattr(phys.DualEnvelope, "candidate", candidate)
    marks = {}

    def fail_now(ctx):
        state["fail"] = True
        marks["at"] = len(ctx.events)

    out, clock = _run(monkeypatch, [5], on_overrun=fail_now)
    assert not out.of("late_hold")
    assert not [k for k, _ in out.ctx.events[marks["at"]:] if k == "approved"]


def test_in_cycle_planning_overrun_still_stops_a_recovering_run(monkeypatch):
    original = phys.plan_candidate
    calls = {"n": 0}

    def slow_plan(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 10:
            time.sleep(0.025)  # in-cycle work alone exceeds the 20 ms cycle budget
        return original(*args, **kwargs)

    monkeypatch.setattr(phys, "plan_candidate", slow_plan)
    out, clock = _run(monkeypatch, [])
    assert isinstance(out.error, RuntimeError)
    assert "20 ms cycle budget" in str(out.error)
    assert not out.of("late_hold")


# ---- recorded timing signatures, both arms ----------------------------------------------------
def _calibrate_recorded(monkeypatch, rec):
    """Make the send-time gap equal the recorded gap: shorten the post-send sleep to the tail."""
    tail = rec["gap_s"] - rec["preflight_s"]
    monkeypatch.setattr(sys.modules[__name__], "OVERRUN_S", tail - NATURAL_GAP_S)


def _stall_planning_once(monkeypatch, seconds, state):
    """Add one in-cycle planning stall (the preflight) to the first cycle after the overrun."""
    original = phys.plan_candidate

    def stalled(*args, **kwargs):
        if state.get("stall") and not state.get("done"):
            state["done"] = True
            t0 = time.monotonic()
            time.sleep(seconds)
            state["preflight_measured"] = time.monotonic() - t0
        return original(*args, **kwargs)

    monkeypatch.setattr(phys, "plan_candidate", stalled)


@pytest.mark.parametrize("arm", ["right", "left"])
def test_recorded_signature_stops_under_our_budget_even_with_recovery(monkeypatch, arm):
    rec = RECORDED[arm]
    state = {}
    _stall_planning_once(monkeypatch, rec["preflight_s"], state)
    _calibrate_recorded(monkeypatch, rec)
    out, clock = _run(monkeypatch, [5], on_overrun=lambda c: state.__setitem__("stall", True),
                      arm=arm, timing_policy=TIMING_OUR_BUDGET)
    assert isinstance(out.error, RuntimeError)
    assert "20 ms cycle budget" in str(out.error)
    assert not out.of("late_hold")


@pytest.mark.parametrize("arm", ["right", "left"])
def test_recorded_signature_is_held_under_taeuk_timing_with_recovery(monkeypatch, arm, capsys):
    rec = RECORDED[arm]
    state = {}
    _stall_planning_once(monkeypatch, rec["preflight_s"], state)
    _calibrate_recorded(monkeypatch, rec)
    out, clock = _run(monkeypatch, [5], on_overrun=lambda c: state.__setitem__("stall", True),
                      arm=arm, timing_policy=TIMING_TAEUK)
    assert out.error is None, out.error
    assert state.get("done"), "the in-cycle preflight stall must have happened"
    assert state["preflight_measured"] >= rec["preflight_s"]
    assert rec["gap_s"] > 0.030  # beyond the 30 ms send gap, so the late path is exercised
    observed = GAP_RE.search(capsys.readouterr().out)
    assert observed, "the transmission-gap late path must have run"
    assert abs(float(observed.group(1)) - rec["gap_s"] * 1000) < 6.0, observed.group(0)
    assert len(out.of("late_hold")) == 1
    idx = _index_of(out, "late_hold")
    later = [f for k, f in out.ctx.events[idx + 1:] if k == "approved"]
    assert len(later) > 10


def test_recorded_signature_is_refused_when_recovery_is_disabled_under_taeuk(monkeypatch):
    rec = RECORDED["right"]
    state = {}
    _stall_planning_once(monkeypatch, rec["preflight_s"], state)
    _calibrate_recorded(monkeypatch, rec)
    out, clock = _run(monkeypatch, [5], config=LateRecoveryConfig(enabled=False),
                      on_overrun=lambda c: state.__setitem__("stall", True),
                      arm="right", timing_policy=TIMING_TAEUK)
    assert isinstance(out.error, RuntimeError)
    assert "deadline" in str(out.error)
    assert not out.of("late_hold")


def test_left_arm_runs_on_time_and_approves_only_the_left_arm(monkeypatch):
    out, clock = _run(monkeypatch, [], arm="left")
    assert out.error is None
    approved = out.of("approved")
    assert len(approved) > 20
    assert {a["side"] for a in approved} == {"left"}
