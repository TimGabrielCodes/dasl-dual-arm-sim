"""Stage 1: the fail-closed command gate. Pure logic, no simulation."""

import numpy as np
import pytest

from dasl_rb5_sim.safety.command_gate import Approval, CommandGate, GateInputs


def clean(**overrides):
    base = dict(
        side="left",
        target_mm=np.array([100.0, 0.0, 300.0]),
        dq_deg=np.zeros(6),
        max_dq_deg=np.full(6, 1.0),
        telemetry_age_s=0.01,
        max_age_s=0.1,
        tracking_error_deg=0.0,
        tracking_tol_deg=0.5,
        interlock_allowed=True,
        late_gap_s=0.02,
        max_gap_s=0.03,
    )
    base.update(overrides)
    return GateInputs(**base)


def test_clean_command_is_approved_with_valid_token():
    d = CommandGate().evaluate(clean())
    assert d.accepted and d.reasons == ()
    assert isinstance(d.approval, Approval) and d.approval.valid


def test_default_is_reject_when_interlock_not_stated():
    g = clean()
    g = GateInputs(**{**g.__dict__, "interlock_allowed": False})
    d = CommandGate().evaluate(g)
    assert not d.accepted and d.approval is None
    assert any(r.startswith("interlock") for r in d.reasons)


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"side": "middle"}, "unknown side"),
        ({"target_mm": np.array([np.nan, 0, 0])}, "target not finite"),
        ({"target_mm": np.array([1.0, 2.0])}, "target not finite"),
        ({"dq_deg": np.array([np.inf, 0, 0, 0, 0, 0])}, "joint increment not finite"),
        ({"max_dq_deg": np.array([np.nan] * 6)}, "joint speed limit invalid"),
        ({"telemetry_age_s": 0.5}, "stale telemetry"),
        ({"telemetry_age_s": -0.1}, "stale telemetry"),
        ({"telemetry_age_s": np.nan}, "stale telemetry"),
        ({"tracking_error_deg": 0.9}, "tracking error"),
        ({"tracking_error_deg": np.nan}, "tracking error not finite"),
        ({"controller_faults": ("collision",)}, "controller: collision"),
        ({"interlock_allowed": False, "interlock_reason": "LEFT CLEARANCE FAULT"}, "interlock: LEFT"),
        ({"measured_stop": "left: J5 margin"}, "measured state"),
        ({"predicted_stop": "J3 7 deg"}, "predicted state"),
        ({"envelope_reason": "outside approved motion envelope"}, "envelope"),
        ({"clearance_reason": "Inter-arm clearance: 3 mm"}, "clearance"),
        ({"leader_reason": "handle read failed"}, "leader"),
        ({"dq_deg": np.array([2.0, 0, 0, 0, 0, 0])}, "joint speed limit exceeded"),
        ({"late_gap_s": 0.2}, "late"),
    ],
)
def test_each_check_rejects(overrides, expected):
    d = CommandGate().evaluate(clean(**overrides))
    assert not d.accepted
    assert d.approval is None
    assert any(expected in r for r in d.reasons), d.reasons


def test_all_reasons_are_reported_not_just_the_first():
    d = CommandGate().evaluate(clean(telemetry_age_s=1.0, clearance_reason="x", interlock_allowed=False))
    assert len(d.reasons) >= 3


def test_forged_approval_is_not_valid():
    forged = Approval(side="left", target_mm=(0.0, 0.0, 0.0), dq_deg=(0.0,) * 6)
    assert forged.valid is False
