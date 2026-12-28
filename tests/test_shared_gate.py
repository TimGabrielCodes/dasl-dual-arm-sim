"""Shared gate construction for the physical loop and the live shadow.

Both loops build CommandGate inputs with safety/cycle_gate.build_gate_inputs. These
tests check the mapping, the strict physical-path envelope in the shadow, the
boundary behaviour of the planner clamp against that envelope, and the shadow's
left-clutch refusal. No hardware and no command channel.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import physical_rectangular_shadow as shadow  # noqa: E402
from dasl_rb5_sim.safety.command_gate import CommandGate  # noqa: E402
from dasl_rb5_sim.safety.cycle_gate import build_gate_inputs  # noqa: E402
from dasl_rb5_sim.safety.dual_envelope import DualEnvelope  # noqa: E402
from dasl_rb5_sim.hardware.transmit import ServoSender  # noqa: E402

from dasl_rb5_sim.hardware.cb06_health import assess_cb06  # noqa: E402
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation  # noqa: E402
from dasl_rb5_sim.simulation import Simulation  # noqa: E402
from shared_planner_interactive import TEST_HOME_DEG, Session, resolve  # noqa: E402

PROFILE = {"speed": 15.0, "accel": 100.0, "joint_speed": 10.0, "lead": 2.0}


@pytest.fixture
def session_factory():
    """Shadow-equivalent session: rectangular workspace, planner sphere 25 mm, commissioning profile."""

    def build(strict=True):
        rig = DASLWorkstation()
        sim = Simulation(viewer=False, workstation=rig, workstation_clearance=0.020)
        home = {s: np.asarray(TEST_HOME_DEG, float) for s in ("left", "right")}
        return Session(resolve("rectangular", profile="commissioning"), sim, rig, home, PROFILE,
                       25.0, 20.0, planner_sphere_mm=shadow.PHYSICAL_TRAVEL_MM, strict_envelope=strict)

    yield build


def fetch_from(session):
    """Test-only telemetry: the stationary simulated pose with idle, healthy state."""

    def fetch():
        q = session.q["right"].copy()
        sdata = shadow.simulated_sdata(q)
        return q, sdata, time.monotonic(), assess_cb06(sdata, active=False)

    return fetch


def _info(**over):
    base = dict(measured_stop=None, predicted_stop=None, envelope=None, clearance=None)
    base.update(over)
    return base


def test_builder_maps_the_envelope_verdict_onto_gate_fields():
    inputs = build_gate_inputs(
        side="right", target_mm=np.zeros(3), dq_deg=np.zeros(6), max_dq_deg=np.ones(6),
        telemetry_age_s=0.01, max_age_s=0.1, tracking_error_deg=0.0, tracking_tol_deg=0.5,
        controller_faults=["fault"], interlock_allowed=True, interlock_reason=None,
        envelope_info=_info(envelope="outside sphere", clearance="too close"),
        leader_reason="stale", late_gap_s=0.02, max_gap_s=0.03,
    )
    assert inputs.envelope_reason == "outside sphere"
    assert inputs.clearance_reason == "too close"
    assert inputs.measured_stop is None and inputs.predicted_stop is None
    assert inputs.controller_faults == ("fault",)
    assert inputs.leader_reason == "stale"
    assert inputs.late_gap_s == 0.02 and inputs.max_gap_s == 0.03


def test_gate_refuses_when_the_shared_envelope_fails():
    inputs = build_gate_inputs(
        side="right", target_mm=np.zeros(3), dq_deg=np.zeros(6), max_dq_deg=np.ones(6),
        telemetry_age_s=0.01, max_age_s=0.1, tracking_error_deg=0.0, tracking_tol_deg=0.5,
        controller_faults=(), interlock_allowed=True, interlock_reason=None,
        envelope_info=_info(envelope="outside sphere"),
    )
    decision = CommandGate().evaluate(inputs)
    assert not decision.accepted
    assert any("outside sphere" in r for r in decision.reasons)


def test_both_loops_build_gate_inputs_through_the_shared_builder():
    physical = (ROOT / "examples/dual_cb06_cartesian_async.py").read_text()
    shadow_src = (ROOT / "examples/physical_rectangular_shadow.py").read_text()
    assert "build_gate_inputs(" in physical
    assert "build_gate_inputs(" in shadow_src
    assert "GateInputs(" not in physical  # the physical loop no longer assembles inputs by hand


def test_shadow_session_uses_the_physical_strict_envelope(session_factory):
    session = session_factory(strict=True)
    assert type(session.env) is DualEnvelope


def test_planner_boundary_targets_are_not_refused_by_the_strict_sphere(session_factory):
    """The planner clamps to the sphere inside the box. The strict DualEnvelope sphere must
    not refuse those clamped boundary targets by rounding. Each far goal lands on the boundary."""
    session = session_factory(strict=True)
    session.gates["right"].wait_release = False
    tcp = session.tcp("right").copy()
    refused = []
    for direction in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1, 0], [1, 1, 1]):
        goal = tcp + 200.0 * np.asarray(direction, float) / np.linalg.norm(direction)
        reason, _notes = session._plan_and_check("right", goal, tcp)
        if reason is not None:
            refused.append((direction, reason))
    assert not refused, refused
    # The envelope really ran for the last boundary proposal (not skipped by a planner refusal).
    assert "right" in session.last_envelope
    assert session.last_envelope["right"]["envelope"] is None


def test_shadow_refuses_a_left_clutch_press(session_factory):
    session = session_factory(strict=True)
    gate = CommandGate()
    controller = shadow.ShadowController(
        session, gate, ServoSender(None), fetch_from(session), max_age_s=0.1,
    )
    left_pressed = SimpleNamespace(q=np.zeros((2, 7)), raw_left=256, raw_right=0, seq=1)
    with pytest.raises(RuntimeError, match="left arm is not enabled"):
        controller.step(left_pressed)
