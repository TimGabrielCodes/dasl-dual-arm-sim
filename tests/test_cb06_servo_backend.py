import time

import numpy as np
import pytest

from dasl_rb5_sim.hardware.cb06_servo_backend import (
    CB06ServoBackend,
    DryRunServoSink,
)


LIMITS = np.deg2rad(
    np.tile([-179.909, 179.909], (6, 1))
)


def submit(backend, side, target, measured, clutch=True):
    return backend.submit(
        side,
        np.deg2rad(target),
        np.deg2rad(measured),
        received_at=time.monotonic(),
        clutch_engaged=clutch,
        joint_limits_rad=LIMITS,
    )


def test_left_ready_pose():
    backend = CB06ServoBackend()

    q = [-161.903, -48.579, -82.449, -40.246, 18.468, -121.570]

    accepted, reason = submit(backend, "left", q, q)

    assert accepted
    assert reason == "DRY RUN COMMAND PREPARED"
    assert len(backend.sink.commands) == 1
    assert backend.sink.commands[0].method == "move_servo_j"


def test_right_j5_mismatch_rejected():
    backend = CB06ServoBackend()

    physical = [156.057, 77.485, 85.334, -68.265, -8.756, -163.4]
    simulated = physical.copy()
    simulated[4] = -30.0

    accepted, reason = submit(
        backend,
        "right",
        simulated,
        physical,
    )

    assert not accepted
    assert reason == "INITIAL POSE MISMATCH"
    assert len(backend.sink.commands) == 0


def test_independent_arms():
    backend = CB06ServoBackend()

    left = [-161, -48, -82, -40, 18, -121]
    right = [156, 77, 85, -68, -8, -163]

    assert submit(backend, "left", left, left)[0]
    assert submit(backend, "right", right, right)[0]

    assert [c.side for c in backend.sink.commands] == [
        "left",
        "right",
    ]


def test_clutch_release():
    backend = CB06ServoBackend()

    q = [0, 0, 0, 0, 0, 0]

    accepted, reason = submit(
        backend,
        "left",
        q,
        q,
        clutch=False,
    )

    assert not accepted
    assert reason == "CLUTCH RELEASED"


def test_hardware_transmission_disabled():
    backend = CB06ServoBackend()

    with pytest.raises(RuntimeError):
        backend.transmit()


def test_stop_resets_state():
    backend = CB06ServoBackend()

    q = [0, 0, 0, 0, 0, 0]

    assert submit(backend, "left", q, q)[0]

    backend.stop("left")

    assert "left" not in backend.validator.last_targets
    assert "left" not in backend.last_submission


def test_rate_limited_target_does_not_advance_continuity():
    backend = CB06ServoBackend(min_period_s=60.0)
    q = np.zeros(6)
    assert submit(backend, "left", q, q)[0]
    next_q = np.array([0.4, 0, 0, 0, 0, 0])
    accepted, reason = submit(backend, "left", next_q, q)
    assert not accepted and reason == "RATE LIMITED"
    np.testing.assert_allclose(backend.validator.last_targets["left"], q)
    assert len(backend.sink.commands) == 1
