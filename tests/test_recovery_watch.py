"""Simulation-only regression tests for DASL recovery safety."""

from types import SimpleNamespace

import numpy as np

from dasl_rb5_sim.safety.recovery import RecoveryWatch


class TestModel:
    """Controlled shoulder margin for isolated safety testing."""

    def shoulder_margin(self, q):
        return 100.0


def settings():
    return SimpleNamespace(
        j5_stop_deg=10.0,
        shoulder_stop_mm=20.0,
        elbow_stop_deg=10.0,
        joint_limit_stop_deg=10.0,
        joint_limit_deg=179.91,
    )


def pose(j5):
    return np.array([
        0.0, -50.0, -60.0, -30.0, j5, 45.0
    ])


def test_right_arm_can_recover_from_measured_j5():
    watch = RecoveryWatch(settings())
    decision = watch.evaluate(
        pose(-8.756), pose(-9.1), TestModel()
    )
    assert decision.allowed
    assert decision.recovering


def test_right_arm_cannot_move_toward_singularity():
    watch = RecoveryWatch(settings())
    decision = watch.evaluate(
        pose(-8.756), pose(-8.0), TestModel()
    )
    assert not decision.allowed


def test_no_movement_is_not_recovery():
    watch = RecoveryWatch(settings())
    q = pose(-8.756)
    assert not watch.evaluate(q, q, TestModel()).allowed


def test_normal_motion_preserves_upstream_policy():
    watch = RecoveryWatch(settings())
    decision = watch.evaluate(
        pose(-35.0), pose(-34.0), TestModel()
    )
    assert decision.allowed
    assert not decision.recovering


def test_normal_motion_cannot_enter_stop_region():
    watch = RecoveryWatch(settings())
    decision = watch.evaluate(
        pose(-12.0), pose(-9.0), TestModel()
    )
    assert not decision.allowed


def test_recovery_cannot_worsen_another_unsafe_margin():
    class UnsafeShoulder:
        def shoulder_margin(self, q):
            return 15.0 - abs(q[4] + 8.756)

    watch = RecoveryWatch(settings())
    decision = watch.evaluate(
        pose(-8.756), pose(-9.1), UnsafeShoulder()
    )
    assert not decision.allowed


def test_nonfinite_input_rejected():
    watch = RecoveryWatch(settings())
    q = pose(-8.756)
    bad = q.copy()
    bad[4] = np.nan
    assert not watch.evaluate(q, bad, TestModel()).allowed
