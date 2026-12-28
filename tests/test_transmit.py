"""Stage 2: the transmit switch. Dry run by default; only approved commands reach a backend."""

import ast
from pathlib import Path

import numpy as np
import pytest

from dasl_rb5_sim.hardware.transmit import InvalidApproval, ServoSender
from dasl_rb5_sim.safety.command_gate import Approval, CommandGate, GateInputs

ROOT = Path(__file__).resolve().parents[1]


class Backend:
    def __init__(self):
        self.calls = []

    def send_servo(self, xyz, rpy):
        self.calls.append((np.array(xyz), np.array(rpy)))


def approved():
    d = CommandGate().evaluate(GateInputs(
        side="right", target_mm=np.array([1.0, 2.0, 3.0]), dq_deg=np.zeros(6),
        max_dq_deg=np.ones(6), telemetry_age_s=0.0, max_age_s=0.1,
        tracking_error_deg=0.0, tracking_tol_deg=0.5, interlock_allowed=True,
    ))
    assert d.accepted
    return d.approval


def test_disabled_sender_is_dry_run_and_never_calls_backend():
    backend = Backend()
    sender = ServoSender(backend)  # default: disabled
    assert sender.enabled is False
    assert sender.send(approved(), [0.0, 0.0, 0.0]) is False
    assert backend.calls == []
    assert sender.transmitted_count == 0
    assert len(sender.records) == 1 and sender.records[0].transmitted is False


def test_enabled_sender_forwards_the_approved_target():
    backend = Backend()
    sender = ServoSender(backend, enabled=True)
    assert sender.send(approved(), [10.0, 20.0, 30.0]) is True
    xyz, rpy = backend.calls[0]
    np.testing.assert_allclose(xyz, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(rpy, [10.0, 20.0, 30.0])
    assert sender.transmitted_count == 1


def test_forged_approval_is_refused_even_when_enabled():
    backend = Backend()
    sender = ServoSender(backend, enabled=True)
    forged = Approval(side="left", target_mm=(0.0, 0.0, 0.0), dq_deg=(0.0,) * 6)
    with pytest.raises(InvalidApproval):
        sender.send(forged, [0.0, 0.0, 0.0])
    assert backend.calls == []


def test_non_finite_orientation_is_refused():
    sender = ServoSender(Backend(), enabled=True)
    with pytest.raises(InvalidApproval):
        sender.send(approved(), [np.nan, 0.0, 0.0])


def test_only_the_sender_calls_servo_methods_in_project_code():
    """Every send_servo call in src/ and examples/ must be the sender's backend call."""
    offenders = []
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "examples").glob("dual_cb06_cartesian_async.py")):
        if path.name.endswith(".before") or ".before" in path.name:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"send_servo", "move_servo_l", "move_servo_j"}:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders, "expected the sender's backend call to be found"
    assert all(o.startswith("src/dasl_rb5_sim/hardware/transmit.py:") for o in offenders), offenders
