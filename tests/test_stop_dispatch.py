"""Clean-exit versus fault-stop dispatch. Offline only: a fake RB5 records calls.

No controller is contacted. The fake is not Taeuk's class; the signature test
checks the real RB5 methods the dispatch calls.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.control.stop_dispatch import (  # noqa: E402
    EMERGENCY_STOP,
    END_STREAMING,
    choose_stop,
    stop_servo_stream,
)

TARGET = np.array([420.0, -110.0, 310.0])
RPY = np.array([90.0, 0.0, -90.0])
HOLD_S = 0.3
PERIOD_S = 0.02


class FakeRB5:
    def __init__(self, fail_with=None):
        self.calls = []
        self.fail_with = fail_with

    def end_streaming(self, xyz, rpy, hold_s, period_s):
        self.calls.append(("end_streaming", xyz, rpy, hold_s, period_s))
        if self.fail_with:
            raise self.fail_with

    def emergency_stop(self):
        self.calls.append(("emergency_stop",))
        if self.fail_with:
            raise self.fail_with

    def names(self):
        return [c[0] for c in self.calls]


# ---- the rule ----------------------------------------------------------------

@pytest.mark.parametrize("error, target, expected", [
    (None, TARGET, END_STREAMING),              # clean exit with a target
    (None, None, EMERGENCY_STOP),               # clean exit, nothing sent yet
    (RuntimeError("gate"), TARGET, EMERGENCY_STOP),
    (RuntimeError("gate"), None, EMERGENCY_STOP),
    (KeyboardInterrupt(), TARGET, EMERGENCY_STOP),  # the async passes None for Ctrl+C
])
def test_rule(error, target, expected):
    assert choose_stop(error, target) == expected


def test_ctrl_c_is_a_clean_exit_when_passed_as_none():
    # The async shutdown passes exit_error=None for KeyboardInterrupt.
    rb5 = FakeRB5()
    assert stop_servo_stream(rb5, None, TARGET, RPY, HOLD_S, PERIOD_S) == END_STREAMING
    assert rb5.names() == ["end_streaming"]


# ---- call order and arguments ------------------------------------------------

def test_clean_exit_ends_servo_mode_normally_only():
    rb5 = FakeRB5()
    action = stop_servo_stream(rb5, None, TARGET, RPY, HOLD_S, PERIOD_S)
    assert action == END_STREAMING
    assert rb5.names() == ["end_streaming"]
    _, xyz, rpy, hold, period = rb5.calls[0]
    np.testing.assert_array_equal(xyz, TARGET)
    np.testing.assert_array_equal(rpy, RPY)
    assert (hold, period) == (HOLD_S, PERIOD_S)


def test_error_uses_emergency_stop_and_never_end_streaming():
    rb5 = FakeRB5()
    action = stop_servo_stream(rb5, RuntimeError("late"), TARGET, RPY, HOLD_S, PERIOD_S)
    assert action == EMERGENCY_STOP
    assert rb5.names() == ["emergency_stop"]


def test_clean_exit_without_a_target_uses_emergency_stop():
    rb5 = FakeRB5()
    assert stop_servo_stream(rb5, None, None, RPY, HOLD_S, PERIOD_S) == EMERGENCY_STOP
    assert rb5.names() == ["emergency_stop"]


def test_exactly_one_stop_call_per_dispatch():
    for error, target in [(None, TARGET), (RuntimeError("x"), TARGET), (None, None)]:
        rb5 = FakeRB5()
        stop_servo_stream(rb5, error, target, RPY, HOLD_S, PERIOD_S)
        assert len(rb5.calls) == 1


def test_stop_failure_is_not_swallowed_here():
    rb5 = FakeRB5(fail_with=TimeoutError("not idle"))
    with pytest.raises(TimeoutError):
        stop_servo_stream(rb5, None, TARGET, RPY, HOLD_S, PERIOD_S)


def test_emergency_failure_is_not_swallowed_here():
    rb5 = FakeRB5(fail_with=TimeoutError("not idle"))
    with pytest.raises(TimeoutError):
        stop_servo_stream(rb5, RuntimeError("late"), TARGET, RPY, HOLD_S, PERIOD_S)


# ---- alignment with the upstream code (read-only) ----------------------------

UPSTREAM = ROOT / "external" / "rb5-lunchbox-packing"


def test_rule_matches_upstream_exit_block():
    text = (UPSTREAM / "teleop" / "__main__.py").read_text()
    assert "if error is None and loop.target is not None:" in text
    assert "rb5.end_streaming(loop.target, loop.rpy, s.safety.hold_on_exit_s, s.servo.period_s)" in text
    assert "rb5.emergency_stop()" in text


def test_upstream_rb5_signatures_match_the_calls():
    from dasl_rb5_sim._teleop.rb5 import RB5

    assert list(inspect.signature(RB5.end_streaming).parameters) == [
        "self", "xyz", "rpy", "hold_s", "period_s",
    ]
    assert list(inspect.signature(RB5.emergency_stop).parameters) == ["self"]


# ---- wiring in the physical script (AST, read-only) --------------------------

ASYNC = ROOT / "examples" / "dual_cb06_cartesian_async.py"


def _main_tree():
    tree = ast.parse(ASYNC.read_text())
    return next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )


def _calls_named(node, name):
    return [
        n for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and ((isinstance(n.func, ast.Name) and n.func.id == name)
             or (isinstance(n.func, ast.Attribute) and n.func.attr == name))
    ]


def test_shutdown_finally_uses_the_dispatch():
    main = _main_tree()
    finals = [t for t in ast.walk(main) if isinstance(t, ast.Try) and t.finalbody]
    shutdown = [
        t for t in finals
        if any(_calls_named(stmt, "shutdown") for stmt in t.finalbody)
    ]
    assert len(shutdown) == 1
    fin = shutdown[0].finalbody
    assert not any(_calls_named(stmt, "stop_active") for stmt in fin)
    assert any(_calls_named(stmt, "shutdown") for stmt in fin)
    assert not any(_calls_named(stmt, "stop_servo_stream") for stmt in fin)


def test_exit_error_is_recorded_and_reraised():
    main = _main_tree()
    handlers = [
        h for t in ast.walk(main) if isinstance(t, ast.Try)
        for h in t.handlers
        if isinstance(h.type, ast.Name) and h.type.id == "BaseException"
    ]
    assert len(handlers) == 1
    body = handlers[0].body
    assigns = [s for s in body if isinstance(s, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "exit_error" for t in s.targets)]
    assert assigns and isinstance(body[-1], ast.Raise)


def test_stream_state_is_initialised_before_the_loop_try():
    main = _main_tree()
    init_line = next(
        s.lineno for s in main.body
        if isinstance(s, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "stream" for t in s.targets)
    )
    first_try = next(s.lineno for s in main.body if isinstance(s, ast.Try))
    assert init_line < first_try


def test_clutch_release_goes_through_the_stream_state():
    main = _main_tree()
    releases = _calls_named(main, "release")
    assert releases, "release path must use ServoStreamState.release"
    assert any(isinstance(a, ast.Name) and a.id == "stop_active" for a in releases[0].args), \
        "release must receive stop_active as its stop callback"
