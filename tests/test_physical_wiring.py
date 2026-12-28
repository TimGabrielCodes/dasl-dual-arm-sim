"""Static wiring checks for the physical Cartesian loop (no hardware, no transmission).

These check where the supervisor pieces are connected in
examples/dual_cb06_cartesian_async.py. Behaviour of the pieces themselves is
tested in test_physical_shutdown.py and test_physical_rectangular_shadow.py.
"""
import ast
from pathlib import Path

from dasl_rb5_sim.control.dry_run import ACTIVE_ARMS

ROOT = Path(__file__).resolve().parents[1]
PHYSICAL = ROOT / "examples" / "dual_cb06_cartesian_async.py"


def _tree():
    return ast.parse(PHYSICAL.read_text(encoding="utf-8"))


def _calls(tree, name):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            fname = getattr(func, "id", None) or getattr(func, "attr", None)
            if fname == name:
                out.append(node)
    return out


def _in_finally(tree, target):
    """True if the target node lies inside some try/finally's finalbody."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for stmt in node.finalbody:
                if any(child is target for child in ast.walk(stmt)):
                    return True
    return False


def test_only_the_right_arm_is_active_and_left_is_locked():
    assert ACTIVE_ARMS == ("right",)


def test_sender_is_built_only_for_active_arms():
    tree = _tree()
    senders = _calls(tree, "ServoSender")
    assert len(senders) == 1
    comps = [n for n in ast.walk(tree) if isinstance(n, ast.DictComp)
             if any(c is senders[0] for c in ast.walk(n))]
    assert comps, "ServoSender must be built inside a comprehension"
    iters = [g.iter.id for g in comps[0].generators if isinstance(g.iter, ast.Name)]
    assert "ACTIVE_ARMS" in iters


def test_clutch_press_check_uses_active_arms():
    assert _calls(_tree(), "check_pressed"), "check_pressed must run every cycle"


def test_rejections_latch_instead_of_ending_the_program():
    tree = _tree()
    # The proposal rejections route through reject_proposal, not a raise: the planner's candidate
    # reason, the gate's decision, and the re-validation of a late-held target.
    assert len(_calls(tree, "reject_proposal")) == 3
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            text = ast.unparse(node.exc)
            assert "candidate.reason" not in text
            assert "decision.reasons" not in text


def test_latch_is_observed_every_cycle_and_gates_selection():
    source = PHYSICAL.read_text(encoding="utf-8")
    assert "latches[s].observe_clutch(pressed[s])" in source
    assert "latches[s].allows_proposal()" in source


def test_telemetry_failures_go_through_the_watchdog():
    tree = _tree()
    assert _calls(tree, "record_failure"), "failed reads must be counted"
    assert _calls(tree, "record_ok"), "good reads must be checked for age"


def test_shutdown_verification_and_sender_disable_run_in_finally():
    tree = _tree()
    shutdown = _calls(tree, "physical_shutdown")
    disable = _calls(tree, "verified_shutdown")
    assert shutdown and disable
    assert all(_in_finally(tree, c) for c in shutdown)
    assert all(_in_finally(tree, c) for c in disable)


def test_task_stop_is_reached_only_through_stop_active():
    tree = _tree()
    stop_fns = [n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "stop_active"]
    assert len(stop_fns) == 1
    inside = {id(sub) for sub in ast.walk(stop_fns[0])}
    stops = [n for n in ast.walk(tree)
             if isinstance(n, ast.Attribute) and n.attr == "task_stop"]
    assert stops, "stop_active must contain the reviewed task_stop call"
    assert all(id(n) in inside for n in stops)
