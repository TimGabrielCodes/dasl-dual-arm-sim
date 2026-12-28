"""The production physical loop, run against mocked hardware.

Every scenario calls examples/dual_cb06_cartesian_async.main() through its
injection seam (see physical_loop_harness.py). No socket is opened and no
command reaches a real controller. "transmit=True" flips the module's
TRANSMIT_ENABLED flag for the test only, so the mock backend receives the
commands the real sender would send; it never touches a robot.
"""
import dataclasses
import time

import numpy as np
import pytest
import rbpodo as rb

import physical_loop_harness as H
from dasl_rb5_sim.inputs.leader_hardware import LeaderStaleError

phys = H.phys
RIGHT_PRESS = dict(raw_right=256)  # clutch byte 1 = pressed


def _press_ramp(n, step=0.002):
    return dict(count=n, raw_right=256, motion=H.ramp(step, joint=0))


def _release(n):
    return dict(count=n)


def _script(*segments):
    s = H.Script()
    for seg in segments:
        s.add(**seg)
    return s


def _interrupt():
    return dict(count=1, action="interrupt")


def _approved(outcome, side="right"):
    return [f for f in outcome.of("approved") if f["side"] == side]


def _index_of(outcome, kind):
    return [i for i, (k, _) in enumerate(outcome.ctx.events) if k == kind]


# ---- normal operation -----------------------------------------------------------

def test_normal_engagement_and_release_dry_run(monkeypatch):
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(40), _release(5), _interrupt()),
        monkeypatch=monkeypatch,
    )
    assert out.error is None
    assert len(_approved(out)) > 0
    assert all(f["transmitted"] is False for f in _approved(out))
    assert out.ctx.commands == []
    assert out.ctx.leader_closed
    assert out.of("exit") == [{"error": None}]


# ---- planner and gate rejection, recovery -----------------------------------------

def test_planner_rejection_latches_until_clutch_release(monkeypatch):
    real = phys.plan_candidate
    calls = {"n": 0}

    def forced(*args, **kwargs):
        cand = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            return dataclasses.replace(cand, reason="forced planner rejection")
        return cand

    monkeypatch.setattr(phys, "plan_candidate", forced)
    out = H.run_physical(
        _script(
            dict(count=3),
            _press_ramp(30),  # first press: rejected, latched while still pressed
            _release(6),      # release: latch clears
            _press_ramp(20),  # second press: proposals resume
            _interrupt(),
        ),
        monkeypatch=monkeypatch,
    )
    assert out.error is None
    rejected = out.of("rejected")
    assert len(rejected) == 1
    assert rejected[0]["reasons"] == ["forced planner rejection"]
    approvals = _approved(out)
    assert approvals, "proposals must resume after the clutch is released"
    # Nothing was approved between the rejection and the release.
    rej_at = _index_of(out, "rejected")[0]
    assert all(i > rej_at for i in _index_of(out, "approved")), "no approval may precede the rejection"
    assert calls["n"] >= 2, "the planner must run again after the release"


def test_gate_rejection_from_tracking_error_then_recovery(monkeypatch):
    def lag_window(ctx, i):
        ctx.follower_mode["right"] = "lag" if 10 <= i < 20 else "ok"

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(45), _release(6), _press_ramp(15), _interrupt()),
        ctx=H.Context(on_leader_call=lag_window),
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    rejected = out.of("rejected")
    assert rejected, "a tracking error above tolerance must be rejected by the gate"
    assert any("tracking" in r.lower() or "track" in r.lower() for r in rejected[0]["reasons"]), rejected
    assert _approved(out), "proposals must resume after release"


# ---- telemetry ----------------------------------------------------------------------

def test_persistent_missing_telemetry_latches_watchdog(monkeypatch):
    def drop(ctx, i):
        if i >= 12:
            ctx.follower_mode["right"] = "none"

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(200), _interrupt()),
        ctx=H.Context(on_leader_call=drop),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "watchdog latched" in str(out.error)
    failures = _index_of(out, "telemetry_failure")
    assert len(failures) >= 3
    # No proposal is approved after telemetry fails.
    assert all(a < failures[0] for a in _index_of(out, "approved"))


def test_outage_that_clears_after_one_failure_does_not_latch(monkeypatch):
    def outage(ctx, i):
        if i == 12:
            ctx.follower_mode["right"] = "none_until_failure"

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(45), _interrupt()),
        ctx=H.Context(on_leader_call=outage),
        monkeypatch=monkeypatch,
    )
    failures = out.of("telemetry_failure")
    assert failures, "the outage must be seen by the loop"
    # The outage clears after one logged failure, so the watchdog must not latch.
    assert "watchdog latched" not in str(out.error)
    if len(failures) < 3:
        assert out.error is None, out.error
        assert _approved(out), "proposals must resume after the outage clears"


def test_communication_failure_at_startup_stops_before_any_proposal(monkeypatch):
    ctx = H.Context(follower_mode={"left": "raise", "right": "ok"})
    out = H.run_physical(_script(dict(count=3), _interrupt()), ctx=ctx, monkeypatch=monkeypatch)
    assert isinstance(out.error, ConnectionError)
    assert out.ctx.created_backends == []
    assert out.ctx.commands == []
    assert out.of("approved") == []


def test_communication_failure_while_streaming_latches_and_stops(monkeypatch):
    def link_down(ctx, i):
        if i >= 15:
            ctx.follower_mode["right"] = "raise"

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(200), _interrupt()),
        ctx=H.Context(on_leader_call=link_down),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "watchdog latched" in str(out.error)
    assert out.of("exit") == [{"error": "RuntimeError"}]
    assert all(a < _index_of(out, "telemetry_failure")[0] for a in _index_of(out, "approved"))


# ---- timing, leader, exits ---------------------------------------------------------

def test_missed_servo_deadline_stops_the_run(monkeypatch):
    def stall(ctx, i):
        if i == 15:
            time.sleep(0.2)  # longer than settings.safety.max_gap_s

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(60), _interrupt()),
        ctx=H.Context(on_leader_call=stall),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "deadline" in str(out.error) and "gap=" in str(out.error)


def test_leader_disconnection_ends_the_run(monkeypatch):
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(15), dict(count=1, action=LeaderStaleError("leader lost"))),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, LeaderStaleError)
    assert out.of("exit") == [{"error": "LeaderStaleError"}]
    assert out.ctx.leader_closed


def test_ctrl_c_is_a_clean_exit(monkeypatch):
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(15), _interrupt()),
        monkeypatch=monkeypatch,
    )
    assert out.error is None
    assert out.of("exit") == [{"error": None}]


def test_unexpected_exception_is_reraised_after_shutdown(monkeypatch):
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(15), dict(count=1, action=RuntimeError("unexpected boom"))),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError) and "unexpected boom" in str(out.error)
    assert out.of("exit") == [{"error": "RuntimeError"}]


# ---- left arm -------------------------------------------------------------------------

@pytest.mark.parametrize("transmit", [False, True])
def test_left_arm_press_is_refused_and_never_transmitted(monkeypatch, transmit):
    script = _script(
        dict(count=3),
        dict(count=20, raw_left=256),  # left clutch pressed
        _interrupt(),
    )
    out = H.run_physical(script, transmit=transmit, monkeypatch=monkeypatch)
    assert isinstance(out.error, RuntimeError)
    assert "left arm is not enabled" in str(out.error)
    assert out.of("approved") == []
    assert all(side == "right" for side, _, _ in out.ctx.commands)
    assert out.ctx.created_backends == ([] if not transmit else [H.IPS["right"]])


# ---- transmission-disabled: no command channel, no command method ------------------

def test_transmission_disabled_never_opens_a_command_channel(monkeypatch):
    """Patch every constructor that opens port 5000 or sends a command, then run
    a full session including shutdown. Any touch fails the run."""

    def forbidden(*args, **kwargs):
        raise AssertionError("command channel opened with transmission disabled")

    monkeypatch.setattr(rb, "Cobot", forbidden)
    monkeypatch.setattr(phys, "RB5", forbidden)
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(40), _release(4), _press_ramp(10), _interrupt()),
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert out.ctx.created_backends == []
    assert out.ctx.stops == [] and out.ctx.commands == []
    assert out.ctx.end_streams == [] and out.ctx.emergency_stops == []
    assert out.of("approved"), "the loop must still plan (dry run)"
    assert all(f["transmitted"] is False for f in out.of("approved"))
    # Telemetry channels are read-only (port 5001), one per arm plus the startup reads.
    assert all(ip in (H.IPS["left"], H.IPS["right"]) for _, ip in out.ctx.channel_opens)


# ---- transmission enabled, mocked backends: shutdown paths -------------------------

def test_stop_not_acknowledged_is_reported_not_confirmed(monkeypatch, capsys):
    ctx = H.Context(stop_ack={"left": True, "right": False})
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(30), _interrupt()),
        ctx=ctx,
        transmit=True,
        monkeypatch=monkeypatch,
    )
    shutdown = out.of("shutdown")
    assert shutdown and shutdown[0]["ok"] is False
    assert "STOP NOT CONFIRMED" in capsys.readouterr().out
    assert out.ctx.stops.count("right") >= 3  # the retries are all made


def test_idle_timeout_after_stop_is_reported(monkeypatch, capsys):
    def never_idle(ctx_, i):
        if i >= 15:  # only once streaming has started; preflight needs state 1
            ctx_.robot_state["right"] = 3  # active arm stays in a non-idle state

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(30), _interrupt()),
        ctx=H.Context(on_leader_call=never_idle),
        transmit=True,
        monkeypatch=monkeypatch,
    )
    assert out.of("shutdown") and out.of("shutdown")[0]["ok"] is False
    assert "STOP NOT CONFIRMED" in capsys.readouterr().out


def test_transmitting_run_duplicate_stops_are_each_acknowledged(monkeypatch):
    out = H.run_physical(
        _script(dict(count=3), _press_ramp(30), _release(4), _interrupt()),
        transmit=True,
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    transmitted = [c for c in out.ctx.commands]
    assert transmitted, "transmitting mode must reach the mock backend"
    assert all(side == "right" for side, _, _ in transmitted)
    # One stop when the clutch is released, one more from the verified shutdown.
    assert out.ctx.stops.count("right") == 2
    assert out.of("shutdown") == [{"side": "right", "ok": True}]
    assert out.ctx.created_backends == [H.IPS["right"]]


# ---- encoder-progress watchdog ------------------------------------------------------
# The stationary fake follower never moves. A sustained clutch hold with requested motion
# must not trip the no-progress check in dry run (nothing reached the controller), but
# must still trip it when the same motion is actually transmitted.

def _sustained_hold(n=220, step=0.0005):
    # Long enough (about 4 s at the 20 ms period) to pass the 2 s no-progress window.
    return _script(dict(count=3), dict(count=n, raw_right=256, motion=H.ramp(step, joint=0)),
                   _interrupt())


def test_sustained_engagement_with_stationary_dry_run_feedback_is_not_a_fault(monkeypatch):
    out = H.run_physical(_sustained_hold(), monkeypatch=monkeypatch)
    assert out.ctx.leader_calls >= 200          # the hold really lasted past the window
    assert out.error is None
    assert not any("No encoder progress" in str(e) for e in [out.error] if e)
    assert len(_approved(out)) > 0
    assert all(f["transmitted"] is False for f in _approved(out))
    assert out.ctx.commands == []


def test_sustained_engagement_with_stationary_feedback_still_faults_when_transmitting(monkeypatch):
    out = H.run_physical(_sustained_hold(), ctx=H.Context(follower_moves=False), transmit=True,
                         monkeypatch=monkeypatch)
    assert isinstance(out.error, RuntimeError)
    assert "No encoder progress during requested motion" in str(out.error)
    assert any(f["transmitted"] for f in _approved(out))
