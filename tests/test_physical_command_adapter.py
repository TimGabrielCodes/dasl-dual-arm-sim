import time

import numpy as np
import pytest

from dasl_rb5_sim.hardware.physical_command_adapter import (
    PhysicalCommandAdapter,
)


LIMITS = np.deg2rad(
    np.tile([-179.909, 179.909], (6, 1))
)


def evaluate(adapter, target, measured, *, clutch=True, age=0):
    return adapter.evaluate(
        "right",
        np.deg2rad(target),
        np.deg2rad(measured),
        received_at=time.monotonic() - age,
        clutch_engaged=clutch,
        joint_limits_rad=LIMITS,
    )


def test_matching_initial_pose():
    adapter = PhysicalCommandAdapter()

    q = [0, -40, -80, 10, 20, 30]

    result = evaluate(adapter, q, q)

    assert result.accepted


def test_right_j5_mismatch():
    adapter = PhysicalCommandAdapter()

    measured = [156, 77, 85, -68, -8.756, -163]
    target = measured.copy()
    target[4] = -30

    result = evaluate(adapter, target, measured)

    assert not result.accepted
    assert result.reason == "INITIAL POSE MISMATCH"


def test_large_step_rejected():
    adapter = PhysicalCommandAdapter()

    q = [0, -40, -80, 10, 20, 30]

    assert evaluate(adapter, q, q).accepted

    target = q.copy()
    target[1] += 5

    result = evaluate(adapter, target, q)

    assert not result.accepted
    assert result.reason == "TARGET STEP TOO LARGE"


def test_stale_state_rejected():
    adapter = PhysicalCommandAdapter()

    q = [0, -40, -80, 10, 20, 30]

    result = evaluate(adapter, q, q, age=1)

    assert not result.accepted


def test_clutch_release_rejected():
    adapter = PhysicalCommandAdapter()

    q = [0, -40, -80, 10, 20, 30]

    result = evaluate(adapter, q, q, clutch=False)

    assert not result.accepted


def test_transmission_impossible():
    adapter = PhysicalCommandAdapter()

    with pytest.raises(RuntimeError):
        adapter.transmit([0] * 6)
