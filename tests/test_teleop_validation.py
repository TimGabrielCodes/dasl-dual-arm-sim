"""Deterministic tests for the dual RB5 teleop acceptance path."""

from types import SimpleNamespace

import numpy as np
import pytest

from dasl_rb5_sim.safety import teleop_validation as validation


class Monitor:
    def __init__(self, reason=None):
        self.reason = reason

    def violation(self, data):
        return self.reason


def setup_case():
    model = SimpleNamespace(
        jnt_range=np.array([[-2.0, 2.0]]),
    )
    data = SimpleNamespace(qpos=np.array([0.0]))
    trial = SimpleNamespace(qpos=np.array([0.0]))
    sim = SimpleNamespace(
        model=model,
        data=data,
        pairs=[(0, 1)],
        arm_monitor=Monitor(),
        workstation_monitor=Monitor(),
    )
    addresses = {"left": np.array([0])}
    joint_ids = {"left": np.array([0])}
    return sim, trial, addresses, joint_ids


def check(sim, trial, addresses, joint_ids, dq=0.1):
    return validation.validate_teleop_step(
        sim, trial, addresses, "left",
        np.array([dq]), joint_ids,
    )


@pytest.fixture(autouse=True)
def fake_forward(monkeypatch):
    monkeypatch.setattr(
        validation.mj, "mj_forward",
        lambda model, data: None,
    )


def test_safe_motion_accepted(monkeypatch):
    monkeypatch.setattr(
        validation.mj, "mj_geomDistance",
        lambda *args: 0.20,
    )
    sim, trial, addresses, joint_ids = setup_case()

    accepted, reason = check(sim, trial, addresses, joint_ids)

    assert reason is None
    np.testing.assert_allclose(accepted, [0.1])
    np.testing.assert_allclose(sim.data.qpos, [0.0])


def test_inter_arm_clearance_rejected(monkeypatch):
    monkeypatch.setattr(
        validation.mj, "mj_geomDistance",
        lambda *args: 0.03,
    )
    sim, trial, addresses, joint_ids = setup_case()

    accepted, reason = check(sim, trial, addresses, joint_ids)

    assert accepted is None
    assert "Inter-arm clearance" in reason
    np.testing.assert_allclose(sim.data.qpos, [0.0])


@pytest.mark.parametrize(
    "monitor,reason",
    [
        ("arm_monitor", "RB5 self-contact"),
        ("workstation_monitor", "Workstation clearance"),
    ],
)
def test_collision_rejected(monkeypatch, monitor, reason):
    monkeypatch.setattr(
        validation.mj, "mj_geomDistance",
        lambda *args: 0.20,
    )
    sim, trial, addresses, joint_ids = setup_case()
    setattr(sim, monitor, Monitor(reason))

    accepted, result = check(sim, trial, addresses, joint_ids)

    assert accepted is None
    assert result == reason
    np.testing.assert_allclose(sim.data.qpos, [0.0])


def test_joint_limit_rejected(monkeypatch):
    monkeypatch.setattr(
        validation.mj, "mj_geomDistance",
        lambda *args: 0.20,
    )
    sim, trial, addresses, joint_ids = setup_case()

    accepted, reason = check(
        sim, trial, addresses, joint_ids, dq=3.0
    )

    assert accepted is None
    assert "joint outside display limits" in reason
    np.testing.assert_allclose(sim.data.qpos, [0.0])


def test_recovery_after_rejection(monkeypatch):
    distance = {"value": 0.01}

    monkeypatch.setattr(
        validation.mj, "mj_geomDistance",
        lambda *args: distance["value"],
    )
    sim, trial, addresses, joint_ids = setup_case()

    rejected, reason = check(sim, trial, addresses, joint_ids)
    assert rejected is None
    assert reason is not None

    # A subsequent safe request must still be accepted.
    distance["value"] = 0.20
    accepted, reason = check(
        sim, trial, addresses, joint_ids, dq=-0.1
    )

    assert reason is None
    np.testing.assert_allclose(accepted, [-0.1])
    np.testing.assert_allclose(sim.data.qpos, [0.0])
