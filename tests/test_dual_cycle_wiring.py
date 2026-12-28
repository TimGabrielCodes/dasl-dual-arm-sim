"""Stage 3: the dual physical script uses the shared gate, sender and planning path.

Checked statically (AST); the script itself needs hardware and is not imported.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from dasl_rb5_sim.control.dual_cycle import apply_operating_profile
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.paths import REPO

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "dual_cb06_cartesian_async.py"


@pytest.fixture(scope="module")
def tree():
    return ast.parse(SCRIPT.read_text())


def imported_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(a.name for a in node.names)
    return names


def assigned_constant(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found at module level")


def test_script_imports_the_shared_decision_path(tree):
    names = imported_names(tree)
    for required in {
        "apply_operating_profile", "plan_candidate", "ServoSender", "CommandGate",
        "build_gate_inputs", "DualArmInterlock", "ArmStatus", "DualEnvelope", "LeaderGate",
    }:
        assert required in names, required


def test_script_has_no_direct_servo_call(tree):
    direct = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr in {"send_servo", "move_servo_l", "move_servo_j", "move_speed_j"}
    ]
    assert direct == []


def test_script_has_no_direct_plan_step_or_predict(tree):
    names = [
        n.func.attr for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "predict" not in names
    assert "plan_step" not in imported_names(tree)


def test_transmission_is_locked_for_right_and_enabled_for_left(tree):
    values = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TRANSMIT_BY_ARM" for t in node.targets
        ):
            values = {k.value: v.value for k, v in zip(node.value.keys, node.value.values)}
    assert values == {"right": False, "left": True}


def test_send_is_reached_only_after_the_gate(tree):
    """In the send section, the sender call must come after gate.evaluate and its rejection check."""
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    lines = {}
    for n in ast.walk(func):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr == "evaluate":
                lines.setdefault("evaluate", n.lineno)
            if n.func.attr == "send" and isinstance(n.func.value, ast.Subscript):
                lines.setdefault("send", n.lineno)
    assert "evaluate" in lines and "send" in lines
    assert lines["evaluate"] < lines["send"]


def test_operating_profile_refuses_values_above_upstream_caps():
    settings, _ = load_settings(REPO / "configs/real.yaml", real=True)
    with pytest.raises(ValueError):
        apply_operating_profile(
            settings, speed_mm_s=1e6, accel_mm_s2=100.0,
            joint_speed_deg_s=10.0, lead_mm=10.0,
        )


def test_operating_profile_only_lowers_limits():
    settings, _ = load_settings(REPO / "configs/real.yaml", real=True)
    before = np.asarray(settings.safety.joint_speed_deg_per_cycle, dtype=float).copy()
    limits = apply_operating_profile(
        settings, speed_mm_s=50.0, accel_mm_s2=500.0,
        joint_speed_deg_s=10.0, lead_mm=10.0,
    )
    assert np.all(limits.max_dq_deg <= before + 1e-12)
    assert np.allclose(limits.max_dq_deg, 10.0 * settings.servo.period_s)
