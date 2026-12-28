"""One arm per run. Right is the transmitting configuration; left stays transmission-locked."""

import numpy as np
import physical_loop_harness as H
import pytest

from dasl_rb5_sim.control.dry_run import ACTIVE_ARMS, select_active_arms
from test_physical_loop_mocked import _interrupt, _press_ramp, _release, _script


def _ramp_left(step_rad, joint=0):
    """Left-leader ramp: moves one joint of the left leader per cycle (the harness ramp is right-only)."""

    def motion(k):
        offset = np.zeros(H.LEADER_DOF)
        offset[joint] = step_rad * k
        return offset, None

    return motion


def test_default_selection_is_right_only():
    assert ACTIVE_ARMS == ("right",)
    assert H.phys.ACTIVE_ARMS == ("right",)


@pytest.mark.parametrize("name, arms", [("right", ("right",)), ("LEFT", ("left",)), (" left ", ("left",))])
def test_selection_maps_to_exactly_one_arm(name, arms):
    assert select_active_arms(name) == arms


def test_both_selects_both_followers_for_the_dual_loop():
    assert select_active_arms("both") == ("left", "right")
    assert select_active_arms(" BOTH ") == ("left", "right")


@pytest.mark.parametrize("bad", ["", "right,left", "rightt", "all", None])
def test_unknown_selection_is_refused(bad):
    with pytest.raises(ValueError):
        select_active_arms(bad)


def test_right_is_locked_and_left_is_enabled_for_supervised_commissioning():
    assert H.phys.TRANSMIT_BY_ARM == {"right": False, "left": True}
    assert H.phys.TRANSMIT_ENABLED is False  # default selection is right, which is locked


def test_left_only_run_is_dry_run_with_no_command_connection(monkeypatch):
    """Left selected: left clutch works, nothing is commanded, no RB5 backend is built."""
    monkeypatch.setattr(H.phys, "ACTIVE_ARMS", ("left",))
    out = H.run_physical(
        _script(dict(count=3), dict(count=60, raw_left=256, motion=_ramp_left(0.0005, joint=0)),
                _release(3), _interrupt()),
        monkeypatch=monkeypatch,
    )
    # A release that falls between the two leader reads of one cycle aborts before any send
    # (fail-safe, existing behaviour). Either a clean end or that abort is acceptable here.
    assert out.error is None or "Clutch released before send" in str(out.error)
    assert out.ctx.created_backends == []
    assert out.ctx.commands == []
    assert all(f["side"] == "left" and f["transmitted"] is False for f in out.of("approved"))
    assert len(out.of("approved")) > 0


def test_right_press_in_left_only_run_aborts(monkeypatch):
    """Left selected: a right clutch press ends the run and nothing is commanded."""
    monkeypatch.setattr(H.phys, "ACTIVE_ARMS", ("left",))
    out = H.run_physical(
        _script(dict(count=3), dict(count=20, raw_right=256, motion=H.ramp(0.0005, joint=0)),
                _interrupt()),
        monkeypatch=monkeypatch,
    )
    assert isinstance(out.error, RuntimeError)
    assert "right arm is not enabled" in str(out.error)
    assert out.ctx.commands == []
    assert out.ctx.created_backends == []


# ---- left tool configuration and FK discrepancy (offline) ---------------------------

HOME_DEG = np.array((0.0, 0.0, 105.0, 0.0, 90.0, 0.0))


def test_each_arm_uses_its_own_verified_tcp_offset():
    from dasl_rb5_sim.hardware.tcp_config import VERIFIED_OFFSET_MM

    assert np.allclose(H.phys.CONFIGURED_TCP_MM["right"], (0.0, 0.0, 0.0))
    assert np.allclose(H.phys.CONFIGURED_TCP_MM["left"], (0.0, -187.0, -40.0))
    assert np.allclose(VERIFIED_OFFSET_MM["left"], (0.0, -187.0, -40.0))


def test_left_offset_misapplied_to_right_is_far_outside_fk_tolerance():
    """The provisional/left offset must never reach the right model: the gap is about 191 mm,
    far beyond the 5 mm startup FK tolerance that would refuse the start."""
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim.hardware.tcp_config import MAX_FK_ERROR_MM, verified_offset

    right_ok = RB5Model(verified_offset("right")).tcp(HOME_DEG)[0]
    right_wrong = RB5Model(verified_offset("left")).tcp(HOME_DEG)[0]
    gap = float(np.linalg.norm(right_wrong - right_ok))
    assert gap > 100.0
    assert gap > MAX_FK_ERROR_MM * 10


def test_left_home_tcp_matches_the_recorded_left_reading():
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim.hardware.tcp_config import verified_offset

    p = RB5Model(verified_offset("left")).tcp(HOME_DEG)[0]
    assert np.allclose(p, (373.51, -110.70, 200.41), atol=0.01)


def test_left_only_dry_run_cannot_open_any_command_connection(monkeypatch):
    """Left selected, transmission locked: rb.Cobot and the RB5 backend must never be touched."""
    import rbpodo as rb

    def forbidden(*a, **k):
        raise AssertionError("command connection attempted in left-only dry run")

    monkeypatch.setattr(H.phys, "ACTIVE_ARMS", ("left",))
    monkeypatch.setattr(rb, "Cobot", forbidden)
    monkeypatch.setattr(H.phys, "RB5", forbidden)
    out = H.run_physical(
        _script(dict(count=3), dict(count=40, raw_left=256, motion=_ramp_left(0.0005, joint=0)),
                _release(3), _interrupt()),
        monkeypatch=monkeypatch,
    )
    assert not any(isinstance(e, AssertionError) for e in [out.error] if e)
    assert out.ctx.commands == [] and out.ctx.created_backends == []
    # This run passes transmit=False, so it is dry even though the config enables left.
    assert H.phys.TRANSMIT_BY_ARM["left"] is True
    assert all(f["transmitted"] is False for f in out.of("approved"))


def test_left_only_startup_prints_the_live_fk_residual(monkeypatch, capsys):
    """The dry-run startup must show the left FK residual (controller minus model), read-only."""
    monkeypatch.setattr(H.phys, "ACTIVE_ARMS", ("left",))
    H.run_physical(_script(dict(count=2), _interrupt()), monkeypatch=monkeypatch)
    text = capsys.readouterr().out
    assert "FK residual (controller - model):" in text
    assert "(limit 5.0 mm" in text
