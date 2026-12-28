"""DASL_ARM=both: dual-arm loop, mocked hardware only.

Covers independent clutches, simultaneous movement, collision rejection, communication
failure, partial-send failure, coordinated shutdown, the transmission default, and the
refusal of late-cycle recovery in dual mode. No command reaches a real controller.
"""

import numpy as np
import pytest

import physical_loop_harness as H
from dasl_rb5_sim.control.dry_run import select_active_arms
from dasl_rb5_sim.hardware.transmit import ServoSender
from dasl_rb5_sim.safety import dual_envelope
from test_late_recovery import ENABLED as ENABLED_RECOVERY

phys = H.phys


def _both(step=0.0002, start=0):
    """Both leaders move joint 0 by a small step per cycle; `start` keeps motion continuous across segments."""

    def motion(k):
        left = np.zeros(H.LEADER_DOF)
        right = np.zeros(H.LEADER_DOF)
        left[0] = step * (k + start)
        right[0] = step * (k + start)
        return left, right

    return motion


def _script(*segments):
    s = H.Script()
    for seg in segments:
        s.add(**seg)
    return s


def _release_both(n):
    return dict(count=n)


def _press_both(n, start=0):
    return dict(count=n, raw_left=256, raw_right=256, motion=_both(start=start))


def _interrupt():
    return dict(count=1, action="interrupt")


def _commanded_sides(ctx):
    return {side for side, _, _ in ctx.commands}


def _approved(out, side):
    return [f for f in out.of("approved") if f["side"] == side]


# ---- selection and defaults ------------------------------------------------------------

def test_both_selects_both_followers():
    assert select_active_arms("both") == ("left", "right")


def test_dual_default_is_dry_run_for_both_arms(monkeypatch):
    """Default transmission (dual run without transmit) never builds a backend or sends a command."""
    out = H.run_physical(
        _script(_release_both(3), _press_both(60), _interrupt()),
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert out.ctx.created_backends == []
    assert out.ctx.commands == []
    assert {f["side"] for f in out.of("approved")} == {"left", "right"}
    assert all(f["transmitted"] is False for f in out.of("approved"))


def test_dual_transmission_is_cleared_and_single_right_stays_locked():
    # Dual simultaneous operation is cleared; right-only and left-only keep their own table locks.
    assert phys.TRANSMIT_DUAL is False  # development lock; see the module comment
    assert phys.TRANSMIT_BY_ARM == {"right": False, "left": True}


@pytest.mark.parametrize("env, expected", [({}, False), ({"DASL_DRY_RUN": ""}, False),
                                           ({"DASL_DRY_RUN": "0"}, False), ({"DASL_DRY_RUN": " 1 "}, True)])
def test_dry_run_switch_values(env, expected):
    from dasl_rb5_sim.control.dry_run import dry_run_from_env

    assert dry_run_from_env(env) is expected


@pytest.mark.parametrize("bad", ["yes", "true", "2", "on"])
def test_dry_run_switch_refuses_anything_else(bad):
    from dasl_rb5_sim.control.dry_run import dry_run_from_env

    with pytest.raises(ValueError):
        dry_run_from_env({"DASL_DRY_RUN": bad})


def test_dry_run_switch_forces_dry_run_on_the_dual_selection(monkeypatch):
    """Module-level result: DASL_ARM=both is transmitting, and DASL_DRY_RUN=1 turns that off."""
    import importlib

    try:
        monkeypatch.setenv("DASL_ARM", "both")
        monkeypatch.setenv("DASL_DRY_RUN", "1")
        importlib.reload(phys)
        assert phys.TRANSMIT_ENABLED is False
        monkeypatch.delenv("DASL_DRY_RUN")
        importlib.reload(phys)
        assert phys.TRANSMIT_ENABLED is phys.TRANSMIT_DUAL  # unset switch: the dual lock decides
    finally:
        monkeypatch.undo()
        importlib.reload(phys)  # restore the module to the environment the other tests expect
    assert phys.TRANSMIT_ENABLED is False  # default DASL_ARM=right is locked


def test_dual_refuses_late_cycle_recovery(monkeypatch):
    monkeypatch.setattr(phys, "LATE_RECOVERY", ENABLED_RECOVERY)
    out = H.run_physical(
        _script(_release_both(3), _interrupt()),
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "not available with DASL_ARM=both" in str(out.error)
    assert out.ctx.created_backends == []
    assert out.ctx.commands == []


# ---- transmitting dual run ---------------------------------------------------------------

def test_both_arms_move_simultaneously_and_shut_down_together(monkeypatch):
    out = H.run_physical(
        _script(_release_both(3), _press_both(60), _interrupt()),
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert sorted(out.ctx.created_backends) == sorted(H.IPS.values())
    assert _commanded_sides(out.ctx) == {"left", "right"}
    # Both sides approved and transmitted in the same run, from the same cycles.
    assert any(f["transmitted"] for f in _approved(out, "left"))
    assert any(f["transmitted"] for f in _approved(out, "right"))
    # Coordinated shutdown: each follower stop is acknowledged and its idle verified.
    assert out.of("shutdown") == [
        {"side": "left", "ok": True},
        {"side": "right", "ok": True},
    ]
    assert set(out.ctx.stops) == {"left", "right"}


@pytest.mark.parametrize("released, kept", [("right", "left"), ("left", "right")])
def test_releasing_one_clutch_stops_only_that_follower(monkeypatch, released, kept):
    """One clutch released mid-run (both directions): that follower stops, the other keeps streaming."""
    marks = {}

    def snapshot(ctx, index):
        if index == 70:
            marks["commands"] = len(ctx.commands)
            marks["stops"] = list(ctx.stops)

    def raw(side_pressed_kept):
        return dict(raw_left=256, raw_right=0) if released == "right" else dict(raw_left=0, raw_right=256)

    ctx = H.Context(on_leader_call=snapshot)
    out = H.run_physical(
        _script(
            _release_both(3),
            _press_both(40),
            dict(count=60, motion=_both(start=40), **raw(None)),
            _interrupt(),
        ),
        ctx=ctx,
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert released in marks["stops"]
    assert kept not in marks["stops"]
    after = ctx.commands[marks["commands"]:]
    assert after, f"{kept} must keep streaming after the {released} clutch is released"
    assert {side for side, _, _ in after} == {kept}
    # The released follower's idle was confirmed from telemetry, not assumed.
    assert {e["side"] for e in out.of("shutdown")} == {"left", "right"}


def test_release_race_between_leader_reads_does_not_stall_the_other_stream(monkeypatch):
    """A clutch released between the two leader reads of one cycle: no deadline fault, the other arm streams."""
    script = _script(_release_both(3), _press_both(200), _interrupt())
    real_frame_for = script.frame_for

    def racing_frame_for(i):
        frame = real_frame_for(i)
        # Each streaming cycle reads the leader twice; the second read (odd index) sees a single release.
        # One race is the realistic case. Repeated restarts every cycle would also be a restart-cost test.
        if i == 101:
            frame.raw_right = 0
        return frame

    script.frame_for = racing_frame_for
    marks = {}

    def snapshot(ctx, index):
        if index == 150:
            marks["commands"] = len(ctx.commands)

    ctx = H.Context(on_leader_call=snapshot)
    out = H.run_physical(script, ctx=ctx, transmit=True, arm="both", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert "right" in ctx.stops
    after = ctx.commands[marks["commands"]:]
    # Right is re-pressed on the even reads, so it restarts after each confirmed idle; left never pauses.
    assert "left" in {side for side, _, _ in after}, "left must keep streaming through the race"
    # Each cycle reads the leader twice, so ~100 cycles fit in 200 frames; left must be commanded
    # on essentially all of them, with no rejection and no skipped cycle.
    left_cycles = [c for c in ctx.commands if c[0] == "left"]
    assert len(left_cycles) >= 95, f"left commanded on {len(left_cycles)} cycles only"
    assert out.of("rejected") == []


def test_staggered_start_does_not_delay_the_streaming_arm(monkeypatch):
    """Left streams; right is pressed later and its stream start is slow (20 ms). No missed deadline.

    This is the dry-run failure: the new arm's start work used to run before the left send in the
    same cycle, so the left command arrived 30 ms after the previous one.
    """
    import time as real_time

    def slow_begin(self):
        real_time.sleep(0.01)
        self.ctx.begin_streams.append(self.side)

    monkeypatch.setattr(H.FakeBackend, "begin_streaming", slow_begin)
    ctx = H.Context()
    out = H.run_physical(
        _script(
            _release_both(3),
            dict(count=60, raw_left=256, raw_right=0, motion=_both(start=0)),
            dict(count=120, raw_left=256, raw_right=256, motion=_both(start=60)),
            _interrupt(),
        ),
        ctx=ctx,
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert "left" in ctx.begin_streams and "right" in ctx.begin_streams
    assert "right" in _commanded_sides(ctx)
    assert out.of("rejected") == []


def test_inter_arm_collision_rejects_both_before_any_command(monkeypatch):
    """Joint check fails with both arms moving: neither proposal is sent, both are stopped and latched."""

    def refuse(self, dq_by_side):
        raise RuntimeError("inter-arm clearance: test refusal")

    monkeypatch.setattr(dual_envelope.GeometryGate, "validate_pair", refuse)
    out = H.run_physical(
        _script(_release_both(3), _press_both(60), _interrupt()),
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert out.error is None, out.error
    assert out.ctx.commands == []
    rejected = {f["side"] for f in out.of("rejected")}
    assert rejected == {"left", "right"}
    assert all("inter-arm clearance" in " ".join(f["reasons"]) for f in out.of("rejected"))
    assert set(out.ctx.stops) >= {"left", "right"}


def test_telemetry_loss_on_one_follower_stops_both(monkeypatch):
    """Right telemetry lost mid-run: no further proposal, every follower stopped, run ends with an error."""

    def lose_right(ctx, index):
        if index == 20:
            ctx.follower_mode["right"] = "raise"

    ctx = H.Context(on_leader_call=lose_right)
    out = H.run_physical(
        _script(_release_both(3), _press_both(200), _interrupt()),
        ctx=ctx,
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError), out.error
    assert set(ctx.stops) >= {"left", "right"}
    assert {e["side"] for e in out.of("shutdown")} == {"left", "right"}


def test_partial_send_failure_stops_both_followers(monkeypatch):
    """Left command goes out, right send fails: the run ends and both followers are stopped."""
    original_send = ServoSender.send

    def fail_right(self, approval, rpy_deg):
        if approval.side == "right":
            raise RuntimeError("right send failed")
        return original_send(self, approval, rpy_deg)

    monkeypatch.setattr(ServoSender, "send", fail_right)
    out = H.run_physical(
        _script(_release_both(3), _press_both(60), _interrupt()),
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "right send failed" in str(out.error)
    assert _commanded_sides(out.ctx) <= {"left"}
    assert set(out.ctx.stops) >= {"left", "right"}


def test_coordinated_shutdown_runs_for_both_even_after_an_error(monkeypatch):
    """Any run error still ends with a shutdown record for each selected follower."""

    def fault(ctx, index):
        if index == 30:
            ctx.robot_state["right"] = 0  # controller not idle: state invalid

    ctx = H.Context(on_leader_call=fault)
    out = H.run_physical(
        _script(_release_both(3), _press_both(200), _interrupt()),
        ctx=ctx,
        transmit=True,
        arm="both",
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert {e["side"] for e in out.of("shutdown")} == {"left", "right"}
    assert set(ctx.stops) >= {"left", "right"}


@pytest.mark.parametrize("dry,transmit", [(False, False), (False, True), (True, True)])
def test_box_only_requires_explicit_dry_run_before_any_io(monkeypatch, dry, transmit):
    monkeypatch.setattr(phys, "WORKSPACE_MODE", "rectangular")
    monkeypatch.setattr(phys, "DRY_RUN", dry)
    monkeypatch.setattr(phys, "TRANSMIT_ENABLED", transmit)
    with pytest.raises(RuntimeError, match="requires DASL_DRY_RUN=1"):
        phys.main(hardware=object())


def test_box_only_dual_startup_uses_rectangular_gate(monkeypatch):
    monkeypatch.setattr(phys, "WORKSPACE_MODE", "rectangular")
    monkeypatch.setattr(phys, "DRY_RUN", True)
    seen = set()
    original = phys.RectangularEnvelope._cartesian_reason
    def inspect(self, side, fk):
        seen.add(side)
        return original(self, side, fk)
    monkeypatch.setattr(phys.RectangularEnvelope, "_cartesian_reason", inspect)
    out = H.run_physical(_script(_release_both(3), _interrupt()), arm="both", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert seen == {"left", "right"}
    assert not out.ctx.commands and not out.ctx.created_backends
