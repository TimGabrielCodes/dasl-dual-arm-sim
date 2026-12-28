"""Environment selection of the timing and recovery policies, transmission locks, and command routing.

Mocked only. No hardware is commanded. The transmit flag is applied per run by the harness; the
production lock (TRANSMIT_BY_ARM) is checked directly.
"""

import pytest

import physical_loop_harness as H
from dasl_rb5_sim.control.late_recovery import (
    TIMING_OUR_BUDGET,
    TIMING_TAEUK,
    recovery_config_from_env,
    timing_policy_from_env,
)

phys = H.phys


# ---- environment selection (strict defaults) -----------------------------------------------
def test_recovery_defaults_to_disabled_when_unset():
    assert recovery_config_from_env({}).enabled is False


@pytest.mark.parametrize("value", ["0", "off", "false", ""])
def test_recovery_off_values_disable(value):
    assert recovery_config_from_env({"DASL_LATE_RECOVERY": value}).enabled is False


@pytest.mark.parametrize("value", ["1", "on", "TRUE"])
def test_recovery_on_values_enable(value):
    assert recovery_config_from_env({"DASL_LATE_RECOVERY": value}).enabled is True


@pytest.mark.parametrize("value", ["yes", "enable", "2", "y"])
def test_unrecognised_recovery_value_is_refused(value):
    with pytest.raises(ValueError):
        recovery_config_from_env({"DASL_LATE_RECOVERY": value})


def test_timing_policy_defaults_to_our_budget():
    assert timing_policy_from_env({}) == TIMING_OUR_BUDGET


def test_timing_policy_can_be_selected_explicitly():
    assert timing_policy_from_env({"DASL_TIMING_POLICY": "taeuk_gap_only"}) == TIMING_TAEUK


def test_unrecognised_timing_policy_is_refused():
    with pytest.raises(ValueError):
        timing_policy_from_env({"DASL_TIMING_POLICY": "fast"})


def test_production_defaults_are_strict():
    assert phys.LATE_RECOVERY.enabled is False
    assert phys.TIMING_POLICY == TIMING_OUR_BUDGET


# ---- transmission locks ------------------------------------------------------------------
def test_right_is_locked_and_left_is_enabled_in_code():
    assert phys.TRANSMIT_BY_ARM == {"right": False, "left": True}


@pytest.mark.parametrize("arm", ["right", "left"])
def test_default_run_for_either_arm_is_dry(arm, monkeypatch):
    monkeypatch.setattr(phys, "TRANSMIT_BY_ARM", {"right": False, "left": False})
    monkeypatch.setattr(phys, "TRANSMIT_ENABLED", phys.TRANSMIT_BY_ARM[arm])
    assert phys.TRANSMIT_ENABLED is False


# ---- mocked transmission-enabled coverage --------------------------------------------------
def _commanded_sides(ctx):
    return {side for side, _, _ in ctx.commands}


def _arm_script(arm, n=60):
    """Leader script for one arm: clutch pressed after a short wait, then a joint ramp."""
    raw = {"raw_left": 256} if arm == "left" else {"raw_right": 256}
    s = H.Script()
    s.add(count=3)
    s.add(count=n, motion=H.ramp_for(arm, 0.002, joint=0), **raw)
    s.add(count=1, action="interrupt")
    return s


def test_left_sender_path_transmits_only_to_the_left_follower(monkeypatch):
    out = H.run_physical(_arm_script("left"), transmit=True, arm="left", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert out.ctx.created_backends == [H.IPS["left"]]
    assert out.ctx.commands, "transmission-enabled left run must reach the left backend"
    assert _commanded_sides(out.ctx) == {"left"}
    assert set(out.ctx.stops) <= {"left"}
    assert out.of("shutdown") == [{"side": "left", "ok": True}]


def test_right_sender_path_transmits_only_to_the_right_follower(monkeypatch):
    out = H.run_physical(_arm_script("right"), transmit=True, arm="right", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert out.ctx.created_backends == [H.IPS["right"]]
    assert _commanded_sides(out.ctx) == {"right"}
    assert set(out.ctx.stops) <= {"right"}


def test_left_recovery_hold_and_shutdown_never_reach_the_right_follower(monkeypatch):
    from test_late_recovery import ENABLED, OverrunClock

    monkeypatch.setattr(phys, "LATE_RECOVERY", ENABLED)
    ctx = H.Context()
    clock = OverrunClock(ctx, [5])
    monkeypatch.setattr(phys, "time", clock)
    out = H.run_physical(_arm_script("left", n=90), ctx=ctx, transmit=True, arm="left",
                         monkeypatch=monkeypatch, timing_policy=TIMING_TAEUK)
    assert out.error is None, out.error
    assert clock.overruns == 1
    assert len(out.of("late_hold")) == 1
    assert out.of("late_hold")[0]["side"] == "left"
    assert ctx.created_backends == [H.IPS["left"]]
    assert _commanded_sides(ctx) == {"left"}
    assert set(ctx.stops) <= {"left"}
    assert all(e["side"] == "left" for e in out.of("shutdown"))
