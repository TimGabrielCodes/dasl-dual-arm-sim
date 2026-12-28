"""Backend routing: only the selected follower may get a backend, a command or a stop.

Mocked backends and mocked controller channels. Transmission is enabled in the mock run
(so a backend would be built if the routing were wrong); no hardware is touched.
"""

import physical_loop_harness as H
import pytest

from dasl_rb5_sim.control.dry_run import command_backends
from test_arm_selection import _ramp_left
from test_physical_loop_mocked import _interrupt, _press_ramp, _release, _script

LEFT_IP = "10.0.2.6"
RIGHT_IP = "10.0.2.7"


def _left_script():
    return _script(dict(count=3), dict(count=20, raw_left=256, motion=_ramp_left(0.0005, joint=0)),
                   _release(3), _interrupt())


def _right_script():
    return _script(dict(count=3), _press_ramp(20), _release(3), _interrupt())


def _run_selected(monkeypatch, arm, *, transmit):
    monkeypatch.setattr(H.phys, "ACTIVE_ARMS", (arm,))
    script = _left_script() if arm == "left" else _right_script()
    return H.run_physical(script, transmit=transmit, monkeypatch=monkeypatch)


def _acceptable(out):
    # A release that lands between two leader reads aborts before any send (fail-safe).
    return out.error is None or "Clutch released before send" in str(out.error)


# 1. Left-only with transmission enabled: backend only for 10.0.2.6
def test_left_only_transmit_builds_a_backend_only_for_the_left_follower(monkeypatch):
    out = _run_selected(monkeypatch, "left", transmit=True)
    assert _acceptable(out)
    assert out.ctx.created_backends == [LEFT_IP]


# 2. Right-only with transmission enabled: backend only for 10.0.2.7
def test_right_only_transmit_builds_a_backend_only_for_the_right_follower(monkeypatch):
    out = _run_selected(monkeypatch, "right", transmit=True)
    assert _acceptable(out)
    assert out.ctx.created_backends == [RIGHT_IP]


# 3. Transmission disabled: neither follower gets a backend
@pytest.mark.parametrize("arm", ["left", "right"])
def test_transmission_disabled_constructs_no_backend(monkeypatch, arm):
    out = _run_selected(monkeypatch, arm, transmit=False)
    assert _acceptable(out)
    assert out.ctx.created_backends == []
    assert out.ctx.commands == []


# 4. No command, stream or stop operation reaches the unselected follower
@pytest.mark.parametrize("arm, other", [("left", "right"), ("right", "left")])
def test_no_command_or_stop_reaches_the_unselected_follower(monkeypatch, arm, other):
    out = _run_selected(monkeypatch, arm, transmit=True)
    assert _acceptable(out)
    ctx = out.ctx
    assert all(side == arm for side, _, _ in ctx.commands)
    assert all(side == arm for side in ctx.begin_streams)
    assert all(side == arm for side in ctx.end_streams)
    assert all(side == arm for side in ctx.stops)
    assert all(side == arm for side in ctx.emergency_stops)
    assert other not in [side for side, _, _ in ctx.commands]
    assert ctx.commands, "the selected follower should have received commands in this mock run"


def test_stop_for_an_unselected_arm_is_refused_by_the_helper():
    """The routing helper itself never builds a backend for an arm outside the selection."""
    made = []

    def factory(ip):
        made.append(ip)
        return object()

    backends = command_backends(True, {"left": LEFT_IP, "right": RIGHT_IP}, factory, ("left",))
    assert set(backends) == {"left"}
    assert made == [LEFT_IP]


def test_helpers_require_an_explicit_arm_selection():
    """No default selection: a call without arms is a TypeError, not a silent right-only default."""
    with pytest.raises(TypeError):
        command_backends(True, {"left": LEFT_IP}, lambda ip: object())
