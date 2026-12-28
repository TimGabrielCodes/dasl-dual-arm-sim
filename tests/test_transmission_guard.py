"""Transmission guard across examples/ and src/.

Every call that can move or stop an RB5 must be on the reviewed allowlist.
Legacy physical-motion scripts are allowed to keep their source only if their
main() refuses before doing anything else, and each one is run to prove it.

Taeuk's submodule is outside these trees and is not scanned; it is not
modified by this repository.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (ROOT / "examples", ROOT / "src")

MOTION_CALLS = {
    "send_servo", "move_servo_l", "move_servo_j", "move_j", "move_l",
    "move_speed_j", "move_speed_l", "servo_j", "servo_l", "end_streaming",
}
STOP_CALLS = {"task_stop"}
GUARDED_CALLS = MOTION_CALLS | STOP_CALLS

# (file, enclosing function, call) -> reason. Reviewed exceptions only.
ALLOWED = {
    ("src/dasl_rb5_sim/hardware/transmit.py", "send", "send_servo"):
        "authorized sender: the only path to a backend servo command",
    ("examples/dual_cb06_cartesian_async.py", "stop_active", "task_stop"):
        "clutch-release stop: software stop, not the emergency stop",
    ("src/dasl_rb5_sim/control/stop_dispatch.py", "stop_servo_stream", "end_streaming"):
        "reviewed dispatch: clean exit calls Taeuk's end_streaming; no command of its own",
}

# Legacy physical-motion scripts: source kept, calls allowed only inside
# main(), and main() must refuse before anything else.
LEGACY = {
    "examples/dual_cb06_leader_motion.py",
    "examples/dual_cb06_first_motion.py",
    "examples/dual_cb06_continuous_teleop.py",
    "examples/dual_cb06_cartesian_teleop.py",
}


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def scanned_files():
    for base in SCAN_ROOTS:
        for path in sorted(base.rglob("*")):
            if path.is_file() and ".py" in path.name and path.suffix != ".pyc":
                yield path


def find_calls(rel, text):
    """Return [(lineno, call, chain)] where chain is the enclosing functions."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        pattern = re.compile(
            r"\.(" + "|".join(sorted(GUARDED_CALLS)) + r")\s*\("
        )
        return [
            (i, m.group(1), ("<unparsed>",))
            for i, line in enumerate(text.splitlines(), 1)
            for m in pattern.finditer(line)
        ]

    found = []

    def walk(node, chain):
        for child in ast.iter_child_nodes(node):
            next_chain = chain
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                next_chain = chain + (child.name,)
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr in GUARDED_CALLS
            ):
                found.append((child.lineno, child.func.attr, chain))
            walk(child, next_chain)

    walk(tree, ())
    return found


def unreviewed_calls(rel, text):
    offenders, used = [], set()
    for lineno, call, chain in find_calls(rel, text):
        if call in MOTION_CALLS | STOP_CALLS and rel in LEGACY and "main" in chain:
            continue  # legacy: refused at the top of main(), checked below
        enclosing = chain[-1] if chain else "<module>"
        key = (rel, enclosing, call)
        if key in ALLOWED:
            used.add(key)
            continue
        offenders.append(f"{rel}:{lineno} {call}() in {enclosing}")
    return offenders, used


def test_no_unreviewed_motion_or_stop_call_in_examples_or_src():
    offenders, used = [], set()
    for path in scanned_files():
        o, u = unreviewed_calls(_rel(path), path.read_text(errors="replace"))
        offenders += o
        used |= u
    assert offenders == [], "\n".join(offenders)
    # Every allowlist entry must still match real code (no stale exceptions).
    assert used == set(ALLOWED), set(ALLOWED) - used


def test_scanner_flags_a_new_motion_call_in_a_new_file():
    src = "def run(robot):\n    robot.move_j(q, 10, 10, 5)\n"
    offenders, _ = unreviewed_calls("examples/new_script.py", src)
    assert offenders and "move_j" in offenders[0]


def test_scanner_flags_servo_call_outside_the_sender():
    src = "def go(backend):\n    backend.send_servo(xyz, rpy)\n"
    offenders, _ = unreviewed_calls("src/dasl_rb5_sim/adapters/x.py", src)
    assert offenders


def test_scanner_flags_stop_call_outside_reviewed_path():
    src = "def finish(robot):\n    robot.task_stop(rc)\n"
    offenders, _ = unreviewed_calls("src/dasl_rb5_sim/adapters/x.py", src)
    assert offenders


def test_allowed_sender_call_is_accepted_only_in_its_file():
    src = "def send(self, approval, rpy):\n    self.backend.send_servo(t, rpy)\n"
    ok, _ = unreviewed_calls("src/dasl_rb5_sim/hardware/transmit.py", src)
    bad, _ = unreviewed_calls("src/dasl_rb5_sim/hardware/other.py", src)
    assert ok == [] and bad


def test_unparseable_file_is_still_scanned():
    offenders, _ = unreviewed_calls(
        "examples/broken.py.bak", "def x(:\n  r.move_j(q)\n"
    )
    assert offenders


@pytest.mark.parametrize("rel", sorted(LEGACY))
def test_legacy_main_refuses_before_anything_else(rel):
    tree = ast.parse((ROOT / rel).read_text())
    main = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    first = main.body[0]
    assert isinstance(first, ast.Raise), rel
    assert isinstance(first.exc, ast.Call)
    assert getattr(first.exc.func, "id", None) == "SystemExit", rel


@pytest.mark.parametrize("rel", sorted(LEGACY))
def test_legacy_script_exits_refused_when_run(rel):
    """Run each legacy script. It must exit at the refusal, before any CB06."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / rel)],
        capture_output=True, text=True, timeout=60, cwd=ROOT / "examples",
        input="", env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode != 0
    assert "DISABLED" in proc.stderr


def test_async_gate_inputs_are_not_hard_coded():
    """The physical gate must receive measured values, not constants."""
    tree = ast.parse((ROOT / "examples/dual_cb06_cartesian_async.py").read_text())
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in {
            "controller_ok", "leader_ok", "tracking_error_deg",
        }:
            if isinstance(node.value, ast.Constant):
                bad.append(f"{node.arg}={node.value.value!r} at line {node.lineno}")
    assert bad == []


def test_transmission_default_is_dry_for_both_sides():
    text = (ROOT / "examples/dual_cb06_cartesian_async.py").read_text()
    assert "ARM_MODE, TRANSMIT_BY_ARM = transmission_from_env(os.environ)" in text
    assert re.search(r"^TRANSMIT_ENABLED = TRANSMIT_BY_ARM\[ARM_MODE\]$", text, re.M)
