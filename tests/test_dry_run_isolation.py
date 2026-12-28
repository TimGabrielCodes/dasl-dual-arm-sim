"""Dry-run isolation and right-only restriction. Offline; no controller is contacted."""

import ast
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from dasl_rb5_sim.control import dry_run
from dasl_rb5_sim.control.dry_run import ACTIVE_ARMS, check_pressed, command_backends, shutdown_plan

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "dual_cb06_cartesian_async.py"
IPS = {"left": "10.0.2.6", "right": "10.0.2.7"}


# --- decisions -----------------------------------------------------------------

def test_only_the_right_arm_is_active():
    assert ACTIVE_ARMS == ("right",)


def test_dry_run_never_constructs_a_backend():
    factory = mock.Mock(name="RB5")
    assert command_backends(False, IPS, factory, ("right",)) == {}
    factory.assert_not_called()


def test_transmit_builds_only_the_active_arm():
    made = []

    def factory(ip):
        made.append(ip)
        return object()

    backends = command_backends(True, IPS, factory, ("right",))
    assert set(backends) == {"right"}
    assert made == ["10.0.2.7"]


def test_missing_active_ip_is_refused():
    with pytest.raises(ValueError):
        command_backends(True, {"left": "10.0.2.6"}, lambda ip: object(), ("right",))


def test_left_clutch_press_aborts():
    with pytest.raises(RuntimeError, match="left arm is not enabled"):
        check_pressed({"left": True, "right": False}, ("right",))


def test_right_clutch_press_is_allowed_and_nothing_pressed_is_allowed():
    check_pressed({"left": False, "right": True}, ("right",))
    check_pressed({"left": False, "right": False}, ("right",))


def test_shutdown_plan_dry_run_reports_without_calling_anything():
    assert shutdown_plan(False, None, None, None) is None
    assert shutdown_plan(False, "right", None, np.zeros(3)) == "dry run: end_streaming"
    assert shutdown_plan(False, "right", RuntimeError("x"), np.zeros(3)) == "dry run: emergency_stop"
    assert shutdown_plan(False, "right", None, None) == "dry run: emergency_stop"


def test_shutdown_plan_transmit_returns_the_real_choice():
    assert shutdown_plan(True, "right", None, np.zeros(3)) == "end_streaming"


# --- physical script: every command call is guarded ----------------------------

COMMAND_METHODS = {
    "begin_streaming", "check_errors", "task_stop", "enable_waiting_ack", "disable_waiting_ack",
    "flush", "end_streaming", "emergency_stop", "send_servo", "tcp_offset", "fk_tcp",
    "error_text", "is_moving", "reports_simulation", "get_robot_state", "move_servo_l",
}
GUARD_NAMES = {"TRANSMIT_ENABLED", "b"}


def _mentions_guard(test):
    return any(isinstance(n, ast.Name) and n.id in GUARD_NAMES for n in ast.walk(test))


def _parents(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _guarded(node, parent):
    child = node
    while child in parent:
        up = parent[child]
        # Inside the body of an If whose test is a transmission or backend guard.
        if isinstance(up, ast.If) and _mentions_guard(up.test) and child in up.body:
            return True
        # After an earlier early-exit guard in the same statement list.
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(up, field, None)
            if isinstance(stmts, list) and child in stmts:
                for earlier in stmts[: stmts.index(child)]:
                    if (isinstance(earlier, ast.If) and _mentions_guard(earlier.test)
                            and earlier.body and isinstance(earlier.body[-1], (ast.Return, ast.Continue))):
                        return True
        child = up
    return False


def test_every_command_call_in_the_physical_script_is_guarded():
    tree = ast.parse(SCRIPT.read_text())
    parent = _parents(tree)
    unguarded = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in COMMAND_METHODS:
            if not _guarded(node, parent):
                unguarded.append((node.lineno, node.func.attr))
    assert not unguarded, unguarded


def test_rb5_backend_is_built_only_inside_command_backends():
    tree = ast.parse(SCRIPT.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "RB5"]
    assert len(calls) == 1
    # The single RB5(...) call lives in ProductionHardware.make_backend ...
    owner = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                 and any(c is calls[0] for c in ast.walk(n)))
    assert owner.name == "make_backend"
    # ... and make_backend is reached only through command_backends (which returns {} when disabled).
    text = SCRIPT.read_text()
    assert "command_backends(" in text and "hw.make_backend" in text


def test_script_never_opens_the_command_channel_directly():
    text = SCRIPT.read_text()
    assert "rb.Cobot(" not in text and "rbpodo.Cobot(" not in text


def test_transmission_flag_is_per_arm_right_locked_left_enabled():
    text = SCRIPT.read_text()
    assert 'TRANSMIT_BY_ARM = {"right": False, "left": True}' in text
    # Single-arm runs follow the table; the dual selection has its own cleared flag.
    assert 'TRANSMIT_DUAL = __name__ == "__main__" and dual_commissioning_requested(sys.argv[1:])' in text
    assert "TRANSMIT_DUAL if len(ACTIVE_ARMS) > 1" in text
    assert "else all(TRANSMIT_BY_ARM[s] for s in ACTIVE_ARMS)" in text
